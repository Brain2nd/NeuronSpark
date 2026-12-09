"""Validation probes of the dendritic neuron layers and of the hippocampal layers, read off a whole-row forward.

A probe is attached for the duration of whole-row forwards under ``torch.no_grad()`` (:func:`probing`); it receives
from the layers tensors they form anyway and accumulates sums; :meth:`summary` gives the means.  The rows' input
tokens are given to a probe before each forward (:meth:`DendriticProbe.row` / :meth:`HippocampalProbe.row`): the
document boundaries of the rows are read off them.  A boundary runs from an EOS token ``eos_id`` through the next
document's first token: the EOS and that token, or, for rows whose documents are each written after a start token
(the probe's ``bos_id``), the EOS, the start token and the first token; a boundary the row cuts off is not one.  A
probe changes nothing in the forward, and a layer without one (``probe is None``, the default) does no extra work.

:class:`DendriticProbe`, per dendritic neuron layer and per head, as means over the rows:

* ``retention``: ``exp(A sum_t dt_t)`` over the row, the product of the row's leak factors ``a_t = exp(dt_t A)`` -- the
  fraction of a compartment's potential at the row's first token that is still there after its last token;
* ``retention_horizon``: the same with the sum scaled by ``horizon / T``, the retention of a row ``horizon`` tokens long
  whose steps keep the row's mean (``horizon`` 32768 by default);
* ``exponent``: ``-A sum_t dt_t``, the row's total decay exponent (minus the log of the retention), readable where the
  retention underflows to 0; ``T / exponent`` is the head's e-fold length in tokens at the row's mean step (the rows
  of one probe have one length ``T``, kept in ``probe.T``);
* ``firing``: the fraction of the somatic outputs ``s_t`` released through the threshold (non-zero), and
  ``firing_by_segment``: the same per segment of the row (``segments`` equal parts; one segment by default);
  ``retention_by_segment`` (segments, H): the retention from the row's first token to the end of each segment,
  ``exp(A sum_{t <= end of segment} dt_t)``, the decay curve of the row's start along the row;
* at the document boundaries, as means over the boundaries: ``boundary_retention``, ``exp(A sum_k dt_k)`` over the
  boundary's tokens k, what is left of the old document's potential after the new document's first token;
  ``boundary_step``, the mean step over the boundary's tokens; and ``body_step``, the mean step over the other tokens
  (neither an EOS, a start token nor the token after one): a ``boundary_step`` well above ``body_step`` is a head
  that flushes its compartments at the boundaries; ``boundaries`` counts the boundaries seen (0: the three are NaN).

:class:`HippocampalProbe`, per hippocampal layer, as means over the rows (the pool attention, the copy arbitration,
the spiking FFN and the product-key memory each hand it their tensors):

* ``decay_exponent`` (C,): ``-sum_t log a_t,c`` per decay channel, the channel's total decay exponent over the row
  (``T / decay_exponent`` its e-fold length in tokens); ``clock_exponent`` (H,): ``gamma_h sum_t -mean_c log a_t,c``,
  the head's pool clock run over the row (``T / clock_exponent`` the tokens over which the head's eligibility bias
  reaches one e-fold); at the boundaries ``clock_boundary_step`` and ``clock_body_step``, the mean clock increment
  ``-mean_c log a`` over a boundary's tokens and elsewhere, the hippocampal counterpart of the dendritic
  ``boundary_step``;
* ``write`` (H,): the mean write tag ``sigmoid(g + wb - sparsity)`` of the head, the fraction of a token's value that
  enters the pool; ``gate_firing``: the fraction of non-zero write-gate spikes;
* ``copy_pi``, ``novelty``, ``read_gain``: the means of the copy confidence, the novelty factor and the read gain
  factor ``kappa pi c``;
* ``ffn_in_firing``, ``ffn_gate_firing``, ``ffn_up_firing``: the firing rates of the FFN input neuron and of the
  spiking FFN's gate and up neurons;
* ``pkm_entropy``: the mean entropy (nats) of a token's top-k slot weights per PKM head; ``pkm_slots_used``: the
  fraction of the PKM's slots read at least once over the rows; ``pkm_gate``: the mean PKM read gate ``sigmoid(glog)``;
* ``rope_ext_q``, ``rope_ext_k`` (H,): the share of the head's query / key energy in the RoPE pairs whose wavelength
  exceeds the training row length ``train_len`` (the pairs that never complete a rotation in training: beyond
  ``train_len`` their relative phases are ones training never showed), and ``rope_ext_pairs``, the fraction of the
  pairs that are such (the share a direction-free vector would have);
* ``attn_entropy`` (H,): the entropy (nats) of the pool read's weights per query, the mean over the queries of the
  rows' last ``train_len`` positions (every ``attn_stride``-th row set, as the readings below);
* ``attn_dist`` (H, ATTN_BINS): the pool read's weight by distance, for the queries of the rows' last ``train_len``
  positions (every ``attn_stride``-th row set): bin 0 the query's own event, bin k >= 1 the events
  2^(k-1) <= t - j < 2^k back; ``attn_beyond`` (H,): the weight on events ``train_len`` or more back (what a row
  longer than the training rows reads from beyond their length); ``attn_mean_log2`` (H,): the weight-mean of
  log2(1 + t - j); means over the queries -- the weights as the operator defines them (neuronspark.ops.pool_read),
  recomputed from the heads' queries, keys, clocks and the induction matches (:meth:`HippocampalProbe.pool_scores`);
* ``boundaries``: the boundaries seen.
"""
from __future__ import annotations

import contextlib
import math
from typing import Dict, Iterator, List

import torch
import torch.nn.functional as F

PROBE_NAMES = ("retention", "retention_horizon", "exponent", "firing", "firing_by_segment", "retention_by_segment",
               "boundary_retention", "boundary_step", "body_step", "boundaries")
HIPPOCAMPAL_NAMES = ("decay_exponent", "clock_exponent", "clock_boundary_step", "clock_body_step", "write",
                     "gate_firing", "copy_pi", "novelty", "read_gain", "ffn_in_firing", "ffn_gate_firing",
                     "ffn_up_firing", "pkm_entropy", "pkm_slots_used", "pkm_gate", "rope_ext_q", "rope_ext_k",
                     "rope_ext_pairs", "attn_dist", "attn_beyond", "attn_mean_log2", "attn_entropy", "boundaries")
ATTN_BINS = 17               # distance bins of the pool read's weight: events up to 2^16 back
ATTN_CHUNK = 512             # queries per pass of the pool scores (a (rows, heads, chunk, T) fp32 tensor)


def rope_trained_pairs(pairs: int, base: float, train_len: int) -> int:
    """How many of a head's ``pairs`` RoPE pairs (``theta_j = base^(-j / pairs)``, j from 0) complete at least one
    rotation within ``train_len`` tokens (wavelength ``2 pi / theta_j <= train_len``): the pairs whose every relative
    phase training showed."""
    if int(pairs) <= 0 or float(base) <= 1.0 or int(train_len) <= 0:
        raise ValueError(f"rope_trained_pairs: pairs {pairs}, base {base}, train_len {train_len}")
    x = math.log(train_len / (2 * math.pi)) / math.log(base)                 # j / pairs at the training length
    return max(0, min(int(pairs), int(math.floor(x * pairs)) + 1))


def _boundary_masks(tokens: torch.Tensor, eos_id: int, bos_id, who: str):
    """(the (B, T) EOS mask, the start-token mask or None without a start token)."""
    if tokens.dim() != 2:
        raise ValueError(f"{who}.row: tokens must be (rows, T), got {tuple(tokens.shape)}")
    return tokens == eos_id, (None if bos_id is None else tokens == bos_id)


def _boundary_parts(eos: torch.Tensor, bos=None):
    """From the (B, T) EOS mask and (rows with a start token) the start-token mask: ``width`` the tokens of a boundary
    (2, or 3 with the start token), ``span`` (B, T - width + 1) the boundaries starting at each position that the row
    holds whole (an EOS with a next token; with the start token: an EOS followed by a start token with a next token),
    and ``body`` (B, T) the tokens that are neither an EOS, a start token nor the token after one."""
    B, T = (int(s) for s in eos.shape)
    after = lambda m: torch.cat([m.new_zeros(B, 1), m[:, :-1]], dim=1)
    if bos is None:
        return 2, eos[:, :max(0, T - 1)], ~(eos | after(eos))
    n = max(0, T - 2)
    return 3, eos[:, :n] & bos[:, 1:1 + n], ~(eos | after(eos) | bos | after(bos))


def _over_boundary(steps: torch.Tensor, width: int) -> torch.Tensor:
    """(B, T - width + 1, ...): the sum of ``steps`` (B, T, ...) over the ``width`` tokens starting at each position."""
    T = int(steps.shape[1])
    n = max(0, T - width + 1)
    out = steps[:, :n]
    for k in range(1, width):
        out = out + steps[:, k:k + n]
    return out


def _firing(spikes: torch.Tensor) -> torch.Tensor:
    """(B,) the fraction of non-zero entries per row of (T, B, ...) spikes."""
    T, B = int(spikes.shape[0]), int(spikes.shape[1])
    return (spikes.reshape(T, B, -1) != 0).sum(dim=(0, 2), dtype=torch.float32) / (T * spikes[0, 0].numel())


class DendriticProbe:
    """Per-layer, per-head sums of the probed quantities; :meth:`summary` gives their means over the rows (over the
    boundaries for the boundary readings).  ``eos_id`` is the token that ends a document in the rows; ``bos_id`` the
    token written before every document of the rows (None: none is)."""

    def __init__(self, eos_id: int, horizon: int = 32768, segments: int = 1, bos_id=None) -> None:
        if int(horizon) <= 0 or int(segments) <= 0:
            raise ValueError(f"DendriticProbe: horizon and segments must be positive, got {horizon}, {segments}")
        if bos_id is not None and int(bos_id) == int(eos_id):
            raise ValueError(f"DendriticProbe: the start token {bos_id} is the end token")
        self.eos_id, self.horizon, self.segments = int(eos_id), int(horizon), int(segments)
        self.bos_id = None if bos_id is None else int(bos_id)
        self.T = None                                                # the rows' length, from the first row
        self._eos = None                                             # (B, T) bool, the EOS tokens of the rows of row()
        self._bos = None                                             # (B, T) bool, their start tokens (or None)
        self._read = set()                                           # the layers that read the rows of row()
        self._sums: Dict[int, Dict[str, torch.Tensor]] = {}
        self._rows: Dict[int, int] = {}
        self._counts: Dict[int, Dict[str, int]] = {}                 # per layer: boundaries, body tokens

    @staticmethod
    def targets(model) -> List:
        """The modules this probe attaches to: the mixers of the dendritic neuron layers."""
        return dendritic_mixers(model)

    def row(self, tokens: torch.Tensor) -> None:
        """The input tokens (B, T) of the forward about to run: its document boundaries are read off them.  Every
        probed forward needs its own call (a forward's mixers each read the rows once)."""
        self._eos, self._bos = _boundary_masks(tokens, self.eos_id, self.bos_id, "DendriticProbe")
        self._read = set()

    @torch.no_grad()
    def dendritic(self, mixer, zxbcdt: torch.Tensor, xs: torch.Tensor) -> None:
        """Called by a dendritic mixer in its whole-row forward: ``zxbcdt`` (B, T, proj_dim) its projections (the dt
        rows last), ``xs`` (B T, d_inner) its somatic outputs."""
        B, T, _ = (int(s) for s in zxbcdt.shape)
        H, S = int(mixer.nheads), self.segments
        if T % S:
            raise RuntimeError(f"DendriticProbe: a row of {T} tokens does not split into {S} segments")
        if self.T is None:
            self.T = T
        elif self.T != T:
            raise RuntimeError(f"DendriticProbe: one probe reads rows of one length, got {T} after {self.T}")
        if self._eos is None or tuple(self._eos.shape) != (B, T):
            raise RuntimeError(f"DendriticProbe: probe.row(tokens) of the rows ({B}, {T}) must precede the probed "
                               f"forward" + ("" if self._eos is None else f", got {tuple(self._eos.shape)}"))
        if mixer.layer_idx in self._read:
            raise RuntimeError(f"DendriticProbe: layer {mixer.layer_idx} read the rows of probe.row(tokens) twice: a "
                               "new forward needs its own probe.row(tokens)")
        self._read.add(mixer.layer_idx)
        A = mixer.A()                                                        # (H,) < 0
        dt = F.softplus(zxbcdt[:, :, -H:].float() + mixer.dt_bias)         # (B, T, H) the steps
        log_r = A * dt.sum(dim=1)                                            # (B, H) <= 0: log of the row's retention
        log_r_seg = A * dt.reshape(B, S, T // S, H).sum(dim=2).cumsum(dim=1)     # (B, S, H): to each segment's end
        P = int(mixer.head_dim)
        fired = (xs.reshape(B, S, T // S, H, P) != 0).sum(dim=(0, 2, 4), dtype=torch.float32) / (T // S * P)
        width, span, body_mask = _boundary_parts(self._eos.to(zxbcdt.device),
                                                 None if self._bos is None else self._bos.to(zxbcdt.device))
        over = _over_boundary(dt, width)[span]                               # (n, H) the steps over a boundary
        body = dt[body_mask]                                                 # (n_body, H)
        acc = self._sums.get(mixer.layer_idx)                        # (fired: (S, H), the rows' sum of fractions)
        if acc is None:
            z = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=zxbcdt.device)
            acc = self._sums[mixer.layer_idx] = {"retention": z(H), "retention_horizon": z(H), "exponent": z(H),
                                                 "firing": z(S, H), "retention_by_segment": z(S, H),
                                                 "boundary_retention": z(H), "boundary_step": z(H), "body_step": z(H)}
            self._rows[mixer.layer_idx] = 0
            self._counts[mixer.layer_idx] = {"boundaries": 0, "body": 0}
        acc["retention"] += torch.exp(log_r).sum(dim=0)
        acc["retention_by_segment"] += torch.exp(log_r_seg).sum(dim=0)
        acc["retention_horizon"] += torch.exp(log_r * (self.horizon / T)).sum(dim=0)
        acc["exponent"] += (-log_r).sum(dim=0)
        acc["firing"] += fired
        acc["boundary_retention"] += torch.exp(A * over).sum(dim=0)
        acc["boundary_step"] += (over / width).sum(dim=0)
        acc["body_step"] += body.sum(dim=0)
        self._rows[mixer.layer_idx] += B
        self._counts[mixer.layer_idx]["boundaries"] += int(over.shape[0])
        self._counts[mixer.layer_idx]["body"] += int(body.shape[0])

    def summary(self) -> Dict[int, Dict[str, torch.Tensor]]:
        """``{layer_idx: {name: fp32 on the CPU}}`` in layer order, the means over the rows seen: ``retention``,
        ``retention_horizon``, ``exponent``, ``firing`` (H,), ``firing_by_segment`` and ``retention_by_segment``
        (segments, H); over the boundaries seen: ``boundary_retention``, ``boundary_step``, ``body_step`` (H,; NaN
        when ``boundaries``, their count, is 0)."""
        out = {}
        for i, acc in sorted(self._sums.items()):
            n, nb, nbody = self._rows[i], self._counts[i]["boundaries"], self._counts[i]["body"]
            seg = (acc["firing"] / n).cpu()
            over = lambda v, k: (v / k).cpu() if k else torch.full_like(v, float("nan")).cpu()
            out[i] = {"retention": (acc["retention"] / n).cpu(), "retention_horizon": (acc["retention_horizon"] / n).cpu(),
                      "exponent": (acc["exponent"] / n).cpu(), "firing": seg.mean(dim=0), "firing_by_segment": seg,
                      "retention_by_segment": (acc["retention_by_segment"] / n).cpu(),
                      "boundary_retention": over(acc["boundary_retention"], nb),
                      "boundary_step": over(acc["boundary_step"], nb), "body_step": over(acc["body_step"], nbody),
                      "boundaries": nb}
        return out


class HippocampalProbe:
    """Per hippocampal layer sums of the probed quantities (see the module docstring); :meth:`summary` gives the
    means over the rows.  ``eos_id`` is the token that ends a document in the rows; ``train_len`` the training row
    length, the split of the RoPE pairs and the queries of the pool scores; ``attn_stride``: the pool scores
    (:meth:`pool_scores`, the costly reading) are taken on every ``attn_stride``-th row set given to :meth:`row`;
    ``bos_id`` the token written before every document of the rows (None: none is)."""

    def __init__(self, eos_id: int, train_len: int, attn_stride: int = 1, bos_id=None) -> None:
        if int(train_len) <= 0 or int(attn_stride) <= 0:
            raise ValueError(f"HippocampalProbe: train_len and attn_stride must be positive, got {train_len}, "
                             f"{attn_stride}")
        if bos_id is not None and int(bos_id) == int(eos_id):
            raise ValueError(f"HippocampalProbe: the start token {bos_id} is the end token")
        self.eos_id, self.train_len, self.attn_stride = int(eos_id), int(train_len), int(attn_stride)
        self.bos_id = None if bos_id is None else int(bos_id)
        self.T = None
        self._eos = None
        self._bos = None
        self._read = set()
        self._row_sets = 0
        self._attn_turn = False
        self._sums: Dict[int, Dict[str, torch.Tensor]] = {}
        self._rows: Dict[int, Dict[str, int]] = {}                  # rows seen by each hook, per layer
        self._counts: Dict[int, Dict[str, int]] = {}                 # boundaries, body tokens, per layer

    @staticmethod
    def targets(model) -> List:
        """The modules this probe attaches to: the hippocampal layers."""
        return hippocampal_layers(model)

    def row(self, tokens: torch.Tensor) -> None:
        """The input tokens (B, T) of the forward about to run (see :meth:`DendriticProbe.row`)."""
        self._eos, self._bos = _boundary_masks(tokens, self.eos_id, self.bos_id, "HippocampalProbe")
        self._read = set()
        self._attn_turn = self._row_sets % self.attn_stride == 0
        self._row_sets += 1

    def _acc(self, layer) -> Dict[str, torch.Tensor]:
        acc = self._sums.get(layer.layer_idx)
        if acc is None:
            acc = self._sums[layer.layer_idx] = {}
            self._rows[layer.layer_idx] = {"attention": 0, "copy": 0, "ffn_input": 0, "ffn": 0, "pkm": 0}
            self._counts[layer.layer_idx] = {"boundaries": 0, "body": 0, "queries": 0}
        return acc

    def _add(self, acc: Dict[str, torch.Tensor], name: str, value: torch.Tensor) -> None:
        if name in acc:
            acc[name] += value
        else:
            acc[name] = value.clone()

    @torch.no_grad()
    def attention(self, layer, a: torch.Tensor, gn, gate: torch.Tensor, gains: torch.Tensor, qn, kn) -> None:
        """From the pool attention: ``a`` (T, B, C, 1) the decay per channel, ``gn`` the H-tuple (T, B, dk) of the
        write-gate spikes plus the write bias, ``gate`` (T, B, H dk) the write-gate spikes, ``gains`` (H,) the heads'
        eligibility slopes gamma_h, ``qn`` / ``kn`` the H-tuples (T, B, dk) of the rotated query / key heads (a
        pair's energy is the same before and after the rotation; a per-vector gain cancels in the share)."""
        T, B = int(a.shape[0]), int(a.shape[1])
        if self.T is None:
            self.T = T
        elif self.T != T:
            raise RuntimeError(f"HippocampalProbe: one probe reads rows of one length, got {T} after {self.T}")
        if self._eos is None or tuple(self._eos.shape) != (B, T):
            raise RuntimeError(f"HippocampalProbe: probe.row(tokens) of the rows ({B}, {T}) must precede the probed "
                               f"forward" + ("" if self._eos is None else f", got {tuple(self._eos.shape)}"))
        if layer.layer_idx in self._read:
            raise RuntimeError(f"HippocampalProbe: layer {layer.layer_idx} read the rows of probe.row(tokens) twice: "
                               "a new forward needs its own probe.row(tokens)")
        self._read.add(layer.layer_idx)
        acc = self._acc(layer)
        la = a.reshape(T, B, -1).float().clamp_min(1e-6).log()              # (T, B, C) <= 0
        step = -la.mean(dim=-1)                                              # (T, B) >= 0 the clock increment
        self._add(acc, "decay_exponent", (-la).sum(dim=(0, 1)))              # (C,)
        self._add(acc, "clock_exponent", step.sum(dim=0).sum(dim=0) * gains.float().reshape(-1))     # (H,)
        width, span, body_mask = _boundary_parts(self._eos.to(a.device),
                                                 None if self._bos is None else self._bos.to(a.device))
        st = step.transpose(0, 1)                                            # (B, T)
        over = _over_boundary(st, width)[span]                               # (n,)
        body = st[body_mask]                                                 # (n_body,)
        self._add(acc, "clock_boundary_step", (over / width).sum().reshape(1))
        self._add(acc, "clock_body_step", body.sum().reshape(1))
        write = torch.stack([torch.sigmoid(g.float() - layer.write_sparsity).mean() for g in gn])      # (H,)
        self._add(acc, "write", write * B)
        self._add(acc, "gate_firing", _firing(gate).sum().reshape(1))
        pairs = int(layer.hippocampal_head_dim) // 2
        ext = pairs - rope_trained_pairs(pairs, layer.rope_base, self.train_len)
        for name, heads in (("rope_ext_q", qn), ("rope_ext_k", kn)):
            share = []
            for x in heads:
                e = x.float().reshape(T, B, pairs, 2).pow(2).sum(dim=-1)              # (T, B, pairs)
                share.append((e[..., pairs - ext:].sum(dim=-1) / e.sum(dim=-1).clamp_min(1e-30)).mean())
            self._add(acc, name, torch.stack(share) * B)
        acc["rope_ext_pairs"] = ext / pairs
        self._rows[layer.layer_idx]["attention"] += B
        self._counts[layer.layer_idx]["boundaries"] += int(over.shape[0])
        self._counts[layer.layer_idx]["body"] += int(body.shape[0])

    @torch.no_grad()
    def pool_scores(self, layer, qn: torch.Tensor, kn: torch.Tensor, cum: torch.Tensor, beta: torch.Tensor,
                    qtok: torch.Tensor, ktok: torch.Tensor, orders, scale: float) -> None:
        """From the pool attention, the H heads' read as the operator defines it (neuronspark.ops.pool_read): for the
        queries of the rows' last ``train_len`` positions, the softmax weights over the events j <= t of
        ``scale q_t . k_j + bf16((cum_t - cum_j) + sum_n beta_n,h match_n[t, j])`` (q and k rounded to bf16 as the
        kernel reads them, the matches as neuronspark.modules.induction.induction_window_matches), summed by distance
        bin (``attn_dist`` (H, ATTN_BINS): bin 0 the query's own event, bin k >= 1 the events 2^(k-1) <= t - j < 2^k
        back), on the events ``train_len`` or more back (``attn_beyond`` (H,)) and as the weight-mean of
        log2(1 + t - j) (``attn_mean_log2`` (H,)); taken on every ``attn_stride``-th row set.  ``qn`` / ``kn``
        (T, B, H, dk) the rotated, normalised heads, ``cum`` (T, B, H) the clocks, ``beta`` (orders, H), ``qtok`` /
        ``ktok`` (B, T, n_max) int32 id windows, ``scale`` the score scale."""
        if not self._attn_turn:
            return
        T, B, H = (int(s) for s in qn.shape[:3])
        acc = self._acc(layer)
        orders = tuple(int(n) for n in orders)
        n_max = max(orders)
        tail = min(self.train_len, T)
        dev = qn.device
        q = qn.to(torch.bfloat16).float()
        k = kn.to(torch.bfloat16).float()
        c = cum.float()
        b = beta.float()                                             # (orders, H)
        pos = torch.arange(T, device=dev)
        dist = torch.zeros(H, ATTN_BINS, dtype=torch.float64, device=dev)
        beyond = torch.zeros(H, dtype=torch.float64, device=dev)
        mlog = torch.zeros(H, dtype=torch.float64, device=dev)
        ent = torch.zeros(H, dtype=torch.float64, device=dev)
        for t0 in range(T - tail, T, ATTN_CHUNK):
            t1 = min(T, t0 + ATTN_CHUNK)
            Q = t1 - t0
            tq = pos[t0:t1]
            d = tq.view(Q, 1) - pos.view(1, T)                          # (Q, T): t - j
            bins = torch.where(d <= 0, torch.zeros_like(d),
                               torch.floor(torch.log2(d.clamp_min(1).double())).long() + 1)
            far = (d >= self.train_len).double()
            lg = torch.log2(1.0 + d.clamp_min(0).double())
            m = (d >= 1).view(1, Q, T).expand(B, Q, T)                 # the matches of every order (B, Q, T)
            ms = []
            for n in range(1, n_max + 1):
                m = m & (qtok[:, t0:t1, None, n - 1] == ktok[:, None, :, n - 1])
                if n in orders:
                    ms.append((m & (tq.view(1, Q, 1) >= n - 1) & (pos.view(1, 1, T) >= n)).float())
            x32 = torch.zeros(B, H, Q, T, dtype=torch.float32, device=dev)
            for i in range(len(orders)):                             # fp32 adds in the orders' order, from +0
                x32 = x32 + b[i].view(1, H, 1, 1) * ms[i].unsqueeze(1)
            cq = c[t0:t1].permute(1, 2, 0)                            # (B, H, Q)
            cj = c.permute(1, 2, 0)                                   # (B, H, T)
            bias = ((cq.unsqueeze(3) - cj.unsqueeze(2)) + x32).to(torch.bfloat16).float()
            s = float(scale) * torch.einsum("qbhd,jbhd->bhqj", q[t0:t1], k) + bias
            s = s.masked_fill((d < 0).view(1, 1, Q, T), float("-inf"))
            pw = torch.softmax(s, dim=-1)                            # (B, H, Q, T)
            ent += -(pw * torch.log(pw.clamp_min(1e-30))).sum(dim=3).sum(dim=(0, 2)).double()
            w = pw.sum(dim=0)                                        # (H, Q, T) over the rows
            del pw
            idx = bins.view(1, Q, T).expand(H, Q, T).contiguous()
            dist += torch.zeros(H, Q, ATTN_BINS, device=dev).scatter_add_(2, idx, w).sum(dim=1).double()
            beyond += (w.double() * far).sum(dim=(1, 2))
            mlog += (w.double() * lg).sum(dim=(1, 2))
        self._add(acc, "attn_dist", dist.float())
        self._add(acc, "attn_beyond", beyond.float())
        self._add(acc, "attn_mean_log2", mlog.float())
        self._add(acc, "attn_entropy", ent.float())
        self._counts[layer.layer_idx]["queries"] += B * tail

    @torch.no_grad()
    def copy(self, layer, pi: torch.Tensor, c: torch.Tensor, f: torch.Tensor) -> None:
        """From the copy arbitration: ``pi``, ``c``, ``f`` (T, B) the copy confidence, the novelty factor and the
        read gain factor."""
        acc = self._acc(layer)
        for name, v in (("copy_pi", pi), ("novelty", c), ("read_gain", f)):
            self._add(acc, name, v.float().mean(dim=0).sum().reshape(1))
        self._rows[layer.layer_idx]["copy"] += int(pi.shape[1])

    @torch.no_grad()
    def ffn_input(self, layer, zs: torch.Tensor) -> None:
        """From the FFN input neuron: ``zs`` (T, B, D) its spikes."""
        acc = self._acc(layer)
        self._add(acc, "ffn_in_firing", _firing(zs).sum().reshape(1))
        self._rows[layer.layer_idx]["ffn_input"] += int(zs.shape[1])

    @torch.no_grad()
    def ffn(self, layer, g: torch.Tensor, u: torch.Tensor) -> None:
        """From the spiking FFN: ``g``, ``u`` (T, B, D_ff) the gate and up neurons' spikes."""
        acc = self._acc(layer)
        self._add(acc, "ffn_gate_firing", _firing(g).sum().reshape(1))
        self._add(acc, "ffn_up_firing", _firing(u).sum().reshape(1))
        self._rows[layer.layer_idx]["ffn"] += int(g.shape[1])

    @torch.no_grad()
    def pkm(self, layer, w: torch.Tensor, u: torch.Tensor, glog: torch.Tensor) -> None:
        """From the product-key memory read: ``w`` (T, B, H, k) the slot weights, ``u`` (T, B, H, k) the slot ids,
        ``glog`` (T, B, dv) the read gate logits."""
        acc = self._acc(layer)
        wf = w.float()
        ent = -(wf * wf.clamp_min(1e-30).log()).sum(dim=-1)                  # (T, B, H)
        self._add(acc, "pkm_entropy", ent.mean(dim=(0, 2)).sum().reshape(1))
        self._add(acc, "pkm_gate", torch.sigmoid(glog.float()).mean(dim=(0, 2)).sum().reshape(1))
        used = acc.get("pkm_used")
        if used is None:
            used = acc["pkm_used"] = torch.zeros(int(layer.pkm_n) ** 2, dtype=torch.bool, device=w.device)
        used[u.reshape(-1)] = True
        self._rows[layer.layer_idx]["pkm"] += int(w.shape[1])

    def summary(self) -> Dict[int, Dict[str, torch.Tensor]]:
        """``{layer_idx: {name: fp32 on the CPU}}`` in layer order (the names of ``HIPPOCAMPAL_NAMES``): the means
        over the rows; the clock boundary / body steps over the boundaries / the body tokens (NaN when none);
        ``pkm_slots_used`` the fraction of the slots read; ``rope_ext_pairs`` the fraction of the RoPE pairs beyond
        the training length (a float); the pool-score readings over the queries they were taken on (NaN when none);
        ``boundaries`` the count."""
        out = {}
        for i, acc in sorted(self._sums.items()):
            rows = self._rows[i]
            if len(set(rows.values())) != 1 or not rows["attention"]:
                raise RuntimeError(f"HippocampalProbe: layer {i} did not reach every hook on every row: {rows}")
            n, nb, nbody = rows["attention"], self._counts[i]["boundaries"], self._counts[i]["body"]
            nq = self._counts[i]["queries"]
            over = lambda v, k: (v / k).cpu() if k else torch.full_like(v, float("nan")).cpu()
            s = {name: (acc[name] / n).cpu() for name in HIPPOCAMPAL_NAMES
                 if name not in ("clock_boundary_step", "clock_body_step", "pkm_slots_used", "rope_ext_pairs",
                                 "attn_dist", "attn_beyond", "attn_mean_log2", "attn_entropy", "boundaries")}
            s["rope_ext_pairs"] = acc["rope_ext_pairs"]
            s["clock_boundary_step"] = over(acc["clock_boundary_step"], nb)
            s["clock_body_step"] = over(acc["clock_body_step"], nbody)
            s["pkm_slots_used"] = acc["pkm_used"].float().mean().reshape(1).cpu()
            H = acc["write"].numel()
            s["attn_dist"] = over(acc.get("attn_dist", torch.zeros(H, ATTN_BINS)), nq)
            s["attn_beyond"] = over(acc.get("attn_beyond", torch.zeros(H)), nq)
            s["attn_mean_log2"] = over(acc.get("attn_mean_log2", torch.zeros(H)), nq)
            s["attn_entropy"] = over(acc.get("attn_entropy", torch.zeros(H)), nq)
            s["boundaries"] = nb
            out[i] = s
        return out


def dendritic_mixers(model) -> List:
    """The mixers of the model's dendritic neuron layers, in depth order (``model`` an LM head model or its backbone)."""
    backbone = getattr(model, "backbone", model)
    return [layer.mixer_a for layer in backbone.dendritic_layers]


def hippocampal_layers(model) -> List:
    """The model's hippocampal layers, in depth order (``model`` an LM head model or its backbone)."""
    backbone = getattr(model, "backbone", model)
    return list(backbone.hippocampal_layers)


@contextlib.contextmanager
def probing(model, *probes) -> Iterator:
    """The probes attached to their modules of ``model`` inside the block (each probe's ``targets``), detached on
    exit (also on an error).  Yields the probe when one is given, else the tuple of probes."""
    if not probes:
        raise ValueError("probing: give at least one probe")
    attached = []
    for p in probes:
        for m in p.targets(model):
            if m.probe is not None:
                raise RuntimeError(f"probing: layer {m.layer_idx} already carries a probe")
            attached.append(m)
    seen = set()
    for m in attached:
        if id(m) in seen:
            raise RuntimeError(f"probing: layer {m.layer_idx} is targeted by two probes")
        seen.add(id(m))
    try:
        for p in probes:
            for m in p.targets(model):
                m.probe = p
        yield probes[0] if len(probes) == 1 else probes
    finally:
        for m in attached:
            m.probe = None
