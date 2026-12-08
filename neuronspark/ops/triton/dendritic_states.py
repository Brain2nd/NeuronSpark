"""dendritic-layer chunk states: the dB / dC pieces of the SSD scan's training backward, the chunk states + chunk scan
and the state gradients of GPUs without tensor memory, and the pure-torch references of the chunk states + state
passing (on a datacenter Blackwell GPU the forward pair runs the Gluon kernels of
:mod:`neuronspark.ops.gluon.dendritic_chunk_states`, whose references ``csp_fused_ref`` / ``csp_prefill_ref`` are here,
and the state gradients run :mod:`neuronspark.ops.gluon.dendritic_dstates`).

Internal pieces (not registry ops); ``db_tma`` and ``dc_tma`` are used by
:class:`neuronspark.ops.dendritic_combined.DendriticChunkScanSomaFn`.  For chunk c, position m of the chunk and state
column n (ngroups 1):

* ``db_tma(x, dt, dA_cumsum, dstates, B, ngroups) -> (dB parts, ddA_next workspace, n tiles)``::

      d_h[m, n]  = (x_h[m] . dstates_h[:, n]) exp(min(dA_h[last] - dA_h[m], 0)) dt_h[m]      (dot fp32, then the scale)
      dB[m, n]   = sum_h d_h[m, n]                     one partial per group of DB_HEADS heads
      ws_h[m+1]  = sum_n d_h[m, n] B[m, n]             per n tile (m < cs - 1; slot 0 is not written)

* ``dc_tma(prev_states, dA_cumsum, dout, C, ngroups) -> (dC parts, ddA_prev workspace, n tiles)``::

      e_h[m, n]  = (dout_h[m] . prev_states_h[:, n]) exp(dA_h[m])
      dC[m, n]   = sum_h e_h[m, n]                     one partial per group of DC_HEADS heads
      ws_h[m]    = sum_n e_h[m, n] C[m, n]             per n tile

  The group partials are summed by :func:`neuronspark.ops.triton.dendritic_glue.splits_sum`, the workspace tiles by
  :func:`neuronspark.ops.triton.dendritic_glue.ddA_combine` (fixed head groups: the partition does not depend on the
  device).  x_h / dout_h row blocks and the dstates_h / prev_states_h boxes are loaded through TMA descriptors (rows
  past the sequence end read as zeros).

* ``chunk_states_scan_prefill(B, C, x, dt, dA_cumsum, cb, D, initial_state, keep_states) -> (y, states, final_state)``:
  stages 2 and 4 of the dendritic prefill on the GB10 (compute capability 12.1) as one Triton kernel without tcgen05 /
  tensor memory: the chunk states with their passing (the operands, results and expressions of
  :func:`neuronspark.ops.gluon.dendritic_chunk_states.chunk_states_prefill`, its module docstring) and the chunk scan
  (those of :func:`neuronspark.ops.triton.dendritic_scan.chunk_scan_fwd_tma`).  One program per (batch row, head)
  walks the row's chunks in order: the rows of the chunk from the entering state (blocks of 64 rows: the inter-chunk
  product, the causal intra-chunk products over K steps of 64 tokens, the D skip, one rounding), then the chunk's
  product ``sum_k xs[k]^T B[k]`` over K steps of 64 tokens with the fp32 scaled x as its two bf16 parts (hi, then lo,
  per K step), then ``s_{c+1} = exp(dA_last) s_c + A_c`` in fp32.  The fp32 carry rests in the final-state buffer; a
  row block reads it there and rounds it to C's dtype (the scan's state operand: the state entering the chunk as the
  stage tensors hold it).  x is read once per chunk from the memory and the entering states do not pass through it
  (they are written only for ``keep_states``).

* ``dstates_triton(states, dA_cumsum, dout, C, out_dtype) -> (dstates, ws, n blocks)``: the state gradients of the
  training backward on the GB10 as one Triton kernel without tcgen05 / tensor memory (the operands, results and
  expressions of :func:`neuronspark.ops.gluon.dendritic_dstates.dstates_train`, its module docstring; reference
  ``dstates_train_ref`` there).  One program per (batch row, head) walks the row's chunks in reverse: the block sums
  of ``s_k d`` (blocks of DST_WS_ROWS rows of P), the chunk's product ``sum_t bf16(dout_t exp(dA_t))^T C_t`` over K
  steps of 64 tokens, then ``d = exp(dA_end) d + A_k`` in fp32, stored once in the output dtype.  The fp32 gradient
  rests in a carry buffer between the chunks.

Numerics: one bf16 dot per head and tile with fp32 accumulation, the fp32 row scale applied to the dot result, fp32
sums over heads in head order.  Checked with the per-operator tolerance rule of :mod:`neuronspark.utils.testing`
against the references below.

Launch constants: db and dc (BM 64, BN 64, 4 warps), DB_HEADS / DC_HEADS heads per program; the prefill chunk states +
scan (row blocks of 64, K steps of 64 tokens in both parts, 4 warps, 1 stage); the state gradients (K steps of 64
tokens, 4 warps, 1 stage).  The TMA descriptor kernels need a GPU with TMA (sm_90+).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from neuronspark.ops.triton import require_cuda

#: state columns per slot of the deterministic ddA tile workspaces of db_tma / dc_tma
WS_TILE_N = 32

__all__ = [
    "DB_CFG", "DC_CFG", "CSS_CFG", "DST_CFG", "DST_WS_ROWS",
    "db_tma", "dc_tma", "chunk_states_scan_prefill", "dstates_triton",
    "csp_fused_ref", "csp_prefill_ref", "db_tma_ref", "dc_tma_ref",
]

# ------------------------------------------------------------------------------------------------ launch constants
DB_CFG = (64, 64, 4, 3)        # BM, BN, num_warps, num_stages
DC_CFG = (64, 64, 4, 3)        # BM, BN, num_warps, num_stages
DB_HEADS = 32                  # heads per program of db_tma (one dB partial per group)
DC_HEADS = 32                  # heads per program of dc_tma (one dC partial per group)
CSS_CFG = (64, 64, 64, 4, 1)   # chunk_states_scan_prefill: BM, BK (scan), BK (states), num_warps, num_stages
DST_CFG = (64, 4, 1)           # dstates_triton: BK, num_warps, num_stages
DST_WS_ROWS = 4                # rows of P per block of its state-passing workspace (512 elements at N 128)


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _db_kernel(XD, SD, B, DT, DA, DB, WS, CS, NS, T, NB, NC, H,
               s_b_b, s_b_t, s_b_n, s_dt_b, s_dt_h, s_dt_c, s_da_b, s_da_h, s_da_c,
               s_o_b, s_o_t, s_o_g, s_w_b, s_w_h, s_w_c, s_w_l, s_w_t,
               P: tl.constexpr, HG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # program: an (m, n) tile of chunk c of batch b over the heads of group grp
    n_ntile = NS // BN
    mt = tl.program_id(0) // n_ntile
    nt = tl.program_id(0) % n_ntile
    bi = tl.program_id(1) % NB                    # int32 descriptor coordinates; int64 pointer offsets
    ci = tl.program_id(1) // NB
    b = bi.to(tl.int64)
    c = ci.to(tl.int64)
    grp = tl.program_id(2)
    t0 = c * CS
    m = mt * BM + tl.arange(0, BM)
    n = nt * BN + tl.arange(0, BN)
    live = m < tl.minimum(CS, T - t0)
    bv = tl.load(B + b * s_b_b + (t0 + m)[:, None] * s_b_t + n[None, :] * s_b_n, mask=live[:, None],
                 other=0.0).to(tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    h_end = tl.minimum(grp * HG + HG, H)
    for h in range(grp * HG, h_end):
        xt = XD.load([bi, ci * CS + mt * BM, h * P]).reshape(BM, P)
        st = SD.load([((bi * NC + ci) * H + h) * P, nt * BN])
        d = tl.dot(xt, st)
        hoff = b * s_da_b + h * s_da_h + c * s_da_c
        last = tl.load(DA + hoff + (CS - 1)).to(tl.float32)
        da_m = tl.load(DA + hoff + m, mask=m < CS, other=0.0).to(tl.float32)
        dt_m = tl.load(DT + b * s_dt_b + h * s_dt_h + c * s_dt_c + m, mask=m < CS, other=0.0).to(tl.float32)
        d = d * (tl.exp(tl.minimum(last - da_m, 0.0)) * dt_m)[:, None]
        tl.store(WS + b * s_w_b + h * s_w_h + c * s_w_c + nt * s_w_t + (m + 1).to(tl.int64) * s_w_l,
                 tl.sum(d * bv, axis=1), mask=m < CS - 1)
        acc += d
    tl.store(DB + b * s_o_b + (t0 + m)[:, None] * s_o_t + grp * s_o_g + n[None, :], acc, mask=live[:, None])


@triton.jit
def _dc_kernel(OD, SD, C, DA, DC, WS, CS, NS, T, NB, NC, H,
               s_c_b, s_c_t, s_c_n, s_da_b, s_da_h, s_da_c,
               s_o_b, s_o_t, s_o_g, s_w_b, s_w_h, s_w_c, s_w_l, s_w_t,
               P: tl.constexpr, HG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    n_ntile = NS // BN
    mt = tl.program_id(0) // n_ntile
    nt = tl.program_id(0) % n_ntile
    bi = tl.program_id(1) % NB                    # int32 descriptor coordinates; int64 pointer offsets
    ci = tl.program_id(1) // NB
    b = bi.to(tl.int64)
    c = ci.to(tl.int64)
    grp = tl.program_id(2)
    t0 = c * CS
    m = mt * BM + tl.arange(0, BM)
    n = nt * BN + tl.arange(0, BN)
    live = m < tl.minimum(CS, T - t0)
    cv = tl.load(C + b * s_c_b + (t0 + m)[:, None] * s_c_t + n[None, :] * s_c_n, mask=live[:, None],
                 other=0.0).to(tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    h_end = tl.minimum(grp * HG + HG, H)
    for h in range(grp * HG, h_end):
        ot = OD.load([bi, ci * CS + mt * BM, h * P]).reshape(BM, P)
        st = SD.load([((bi * NC + ci) * H + h) * P, nt * BN])
        e = tl.dot(ot, st)
        da_m = tl.load(DA + b * s_da_b + h * s_da_h + c * s_da_c + m, mask=live, other=0.0).to(tl.float32)
        e = e * tl.exp(da_m)[:, None]
        tl.store(WS + b * s_w_b + h * s_w_h + c * s_w_c + nt * s_w_t + m.to(tl.int64) * s_w_l,
                 tl.sum(e * cv, axis=1), mask=m < CS)
        acc += e
    tl.store(DC + b * s_o_b + (t0 + m)[:, None] * s_o_t + grp * s_o_g + n[None, :], acc, mask=live[:, None])


@triton.jit
def _css_kernel(X, B, C, CB, DT, DA, D, OUT, STP, FNP, INI, FOUT, seqlen, nchunks, keep, sxb, sxl, sbb, sbl, scb,
                scl, H: tl.constexpr, P: tl.constexpr, N: tl.constexpr, CS: tl.constexpr, BM: tl.constexpr,
                BK: tl.constexpr, BKS: tl.constexpr, HAS_INIT: tl.constexpr, TO_OUT: tl.constexpr):
    # program: head h of batch row b, its chunks in order.  Per chunk: the rows of the scan from the entering state
    # (the expressions of dendritic_scan._fwd_kernel), then the chunk's own state and the passing step (those of the
    # Gluon chunk-state kernel).  The fp32 carry rests in the final-state buffer; a row block reads it there and
    # rounds it to C's dtype (the scan's state operand).  TO_OUT: the state after the last chunk is stored in FOUT in
    # FOUT's dtype instead (one rounding of the fp32 state; FOUT may be INI, which the program read at its start).
    h = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    kk = tl.arange(0, BK)
    ks = tl.arange(0, BKS)
    fin = FNP + ((b * H + h) * P + pp[:, None]) * N + nn[None, :]
    if HAS_INIT:
        tl.store(fin, tl.load(INI + ((b * H + h) * P + pp[:, None]) * N + nn[None, :]).to(tl.float32))
    else:
        tl.store(fin, tl.zeros([P, N], tl.float32))
    tl.debug_barrier()                                                 # every thread's store of the carry is done
    xrow = X + b * sxb + h * P
    brow = B + b * sbb
    crow = C + b * scb
    orow = OUT + (b * seqlen * H + h) * P
    d_h = tl.load(D + h).to(tl.float32)
    for c in range(nchunks):
        base = ((b * H + h) * nchunks + c) * CS
        t0 = c * CS
        n_valid = tl.minimum(CS, seqlen - t0)
        da_last = tl.load(DA + base + (CS - 1))
        if keep != 0:
            tl.store(STP + (((b * nchunks + c) * H + h) * P + pp[:, None]) * N + nn[None, :],
                     tl.load(fin).to(STP.dtype.element_ty))
        # ---- the chunk's rows: y[r] = exp(dA_r) C_r s^T + sum_{k <= r} bf16(CB[r, k] exp(min(dA_r - dA_k, 0)) dt_k)
        #      x_k + D x_r, rounded once
        cb_base = CB + ((b * nchunks + c) * CS) * CS
        for r0 in range(0, n_valid, BM):
            rows = r0 + tl.arange(0, BM)
            live_r = rows < n_valid
            tr = (t0 + rows).to(tl.int64)
            da_r = tl.load(DA + base + rows).to(tl.float32)
            c_rows = tl.load(crow + tr[:, None] * scl + nn[None, :], mask=live_r[:, None], other=0.0)
            s_h = tl.load(fin).to(C.dtype.element_ty)
            acc = tl.dot(c_rows, tl.trans(s_h)) * tl.exp(da_r)[:, None]
            k_end = tl.minimum(r0 + BM, n_valid)
            for k0 in range(0, k_end, BK):
                w = tl.load(cb_base + rows[:, None] * CS + (k0 + kk)[None, :])
                da_k = tl.load(DA + base + k0 + kk).to(tl.float32)
                dt_k = tl.load(DT + base + k0 + kk).to(tl.float32)
                w = w * tl.exp(tl.minimum(da_r[:, None] - da_k[None, :], 0.0))
                w = w * dt_k[None, :]
                w = tl.where(rows[:, None] >= (k0 + kk)[None, :], w, 0.0).to(X.dtype.element_ty)
                tk = t0 + k0 + kk
                x_k = tl.load(xrow + tk.to(tl.int64)[:, None] * sxl + pp[None, :], mask=(tk < seqlen)[:, None],
                              other=0.0)
                acc += tl.dot(w, x_k)
            x_r = tl.load(xrow + tr[:, None] * sxl + pp[None, :], mask=live_r[:, None], other=0.0).to(tl.float32)
            acc += x_r * d_h
            tl.store(orow + tr[:, None] * (H * P) + pp[None, :], acc, mask=live_r[:, None])
        # ---- the chunk's own state and the passing step
        acc2 = tl.zeros([P, N], tl.float32)
        for k0 in range(0, CS, BKS):
            tk = t0 + k0 + ks                                          # the K step's tokens
            live = tk < seqlen                                         # a partial last chunk: rows past it weigh 0
            w = tl.exp(tl.minimum(da_last - tl.load(DA + base + k0 + ks), 0.0)) * tl.load(DT + base + k0 + ks)
            xt = tl.load(xrow + tk.to(tl.int64)[:, None] * sxl + pp[None, :], mask=live[:, None], other=0.0)
            xs = tl.where(live[:, None], xt.to(tl.float32) * w[:, None], 0.0)
            hi = xs.to(tl.bfloat16)
            lo = (xs - hi.to(tl.float32)).to(tl.bfloat16)
            bt = tl.load(brow + tk.to(tl.int64)[:, None] * sbl + nn[None, :], mask=live[:, None], other=0.0)
            acc2 = tl.dot(tl.trans(hi), bt, acc2)
            acc2 = tl.dot(tl.trans(lo), bt, acc2)
        s = tl.exp(da_last) * tl.load(fin) + acc2                      # the state-passing step
        tl.debug_barrier()                                             # every thread has read the carry
        if TO_OUT:
            if c == nchunks - 1:
                tl.store(FOUT + ((b * H + h) * P + pp[:, None]) * N + nn[None, :], s.to(FOUT.dtype.element_ty))
            else:
                tl.store(fin, s)
        else:
            tl.store(fin, s)
        tl.debug_barrier()                                             # every thread's store of the carry is done


@triton.jit
def _dst_kernel(DO, C, ST, DA, DST, WS, CAR, seqlen, nchunks, sdb, sdl, scb, scl,
                H: tl.constexpr, P: tl.constexpr, N: tl.constexpr, CS: tl.constexpr, BK: tl.constexpr,
                WSR: tl.constexpr):
    # program: head h of batch row b, its chunks in reverse (the expressions of the Gluon state-gradient kernel).
    # The fp32 gradient d rests in the carry buffer CAR between the chunks.
    NBLK: tl.constexpr = P // WSR
    BW: tl.constexpr = WSR * N
    h = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    kk = tl.arange(0, BK)
    blk = tl.arange(0, NBLK)
    tile = pp[:, None] * N + nn[None, :]                               # an item's (P, N) elements
    blocks = blk[:, None] * BW + tl.arange(0, BW)[None, :]             # the same elements as NBLK blocks of WSR rows
    car = CAR + (b * H + h) * (P * N)
    tl.store(car + tile, tl.zeros([P, N], tl.float32))
    tl.store(DST + ((b * nchunks + nchunks - 1) * H + h) * (P * N) + tile, tl.zeros([P, N], DST.dtype.element_ty))
    tl.store(WS + ((b * H + h) * nchunks) * NBLK + blk, tl.zeros([NBLK], tl.float32))
    tl.debug_barrier()                                                 # every thread's store of the carry is done
    dorow = DO + b * sdb + h * P
    crow = C + b * scb
    for i in range(nchunks - 1):
        k = nchunks - 1 - i
        base = ((b * H + h) * nchunks + k) * CS
        t0 = k * CS
        scale = tl.exp(tl.load(DA + base + (CS - 1)))
        # ws[k, j] = exp(dA_end) sum over block j of s_k d (the gradient before this chunk's update)
        s_k = tl.load(ST + ((b * nchunks + k) * H + h) * (P * N) + blocks).to(tl.float32)
        tl.store(WS + ((b * H + h) * nchunks + k) * NBLK + blk, tl.sum(s_k * tl.load(car + blocks), axis=1) * scale)
        # A_k = sum_t bf16(dout_t exp(dA_t))^T C_t
        acc = tl.zeros([P, N], tl.float32)
        for k0 in range(0, CS, BK):
            tk = t0 + k0 + kk                                          # the K step's tokens
            live = tk < seqlen                                         # a partial last chunk: rows past it weigh 0
            w = tl.exp(tl.load(DA + base + k0 + kk))
            dv = tl.load(dorow + tk.to(tl.int64)[:, None] * sdl + pp[None, :], mask=live[:, None], other=0.0)
            ds = tl.where(live[:, None], dv.to(tl.float32) * w[:, None], 0.0).to(tl.bfloat16)
            ct = tl.load(crow + tk.to(tl.int64)[:, None] * scl + nn[None, :], mask=live[:, None], other=0.0)
            acc = tl.dot(tl.trans(ds), ct, acc)
        d = scale * tl.load(car + tile) + acc                          # the state-passing backward step
        tl.debug_barrier()                                             # every thread has read the carry
        tl.store(car + tile, d)
        tl.store(DST + ((b * nchunks + k - 1) * H + h) * (P * N) + tile, d.to(DST.dtype.element_ty))
        tl.debug_barrier()                                             # every thread's store of the carry is done


# ------------------------------------------------------------------------------------------------ launchers
def _desc3(t4, block_rows):
    """(1, block_rows, P) boxes of a (batch, seqlen, H, P) view whose (H, P) part is contiguous: descriptor over
    (batch, seqlen, H * P) -- rows t >= seqlen read as zeros."""
    batch, seqlen, nh, p = t4.shape
    if t4.stride(3) != 1 or t4.stride(2) != p:
        raise RuntimeError(f"neuronspark.dendritic_states: (H, P) part of a {tuple(t4.shape)} view with strides "
                           f"{tuple(t4.stride())} is not contiguous")
    return TensorDescriptor(t4, [batch, seqlen, nh * p], [t4.stride(0), t4.stride(1), 1], [1, block_rows, p])


def _ws_tiles(dstate, BN):
    tile_count = math.ceil(dstate / WS_TILE_N)
    nvn = triton.cdiv(dstate, BN)
    if nvn > tile_count:
        raise RuntimeError(f"neuronspark.dendritic_states: {nvn} n tiles written, the workspace holds {tile_count}")
    return tile_count, nvn


def db_tma(x, dt, dA_cumsum, dstates, B, ngroups):
    """(dB parts (b, l, ceil(h / DB_HEADS), 1, n) fp32, ddA workspace (b, h, c, l, tiles) fp32, n written tiles)
    (module docstring).  Workspace slot l = 0 of each row is never written and never read."""
    require_cuda(x, "db_tma")
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    dstate = dstates.shape[-1]
    BM, BN, nw, st = DB_CFG
    if ngroups != 1 or headdim not in (16, 32, 64, 128) or dstate > 256:
        raise RuntimeError(f"neuronspark.db_tma: ngroups {ngroups} headdim {headdim} dstate {dstate} (dendritic-layer "
                           "call: 1 / pow2 / <= 256)")
    if dt.shape != (batch, nheads, nchunks, chunk_size) or dA_cumsum.shape != dt.shape:
        raise RuntimeError("neuronspark.db_tma: dt / dA_cumsum shapes")
    if dstates.shape != (batch, nchunks, nheads, headdim, dstate) or B.shape != (batch, seqlen, ngroups, dstate):
        raise RuntimeError("neuronspark.db_tma: dstates / B shapes")
    if dstates.dtype != x.dtype:
        raise RuntimeError(f"neuronspark.db_tma: dstates {dstates.dtype} / x {x.dtype} must agree (one bf16 dot)")
    if not dstates.is_contiguous() or B.stride(-1) != 1 or x.stride(-1) != 1 or dt.stride(-1) != 1 \
            or dA_cumsum.stride(-1) != 1 or (chunk_size % BM) or (dstate % BN):
        raise RuntimeError(f"neuronspark.db_tma: operand layouts or chunk {chunk_size} BM {BM} dstate {dstate} BN {BN} "
                           "not supported")
    tile_count, nvn = _ws_tiles(dstate, BN)
    ws = torch.empty(batch, nheads, nchunks, chunk_size, tile_count, device=x.device, dtype=torch.float32)
    ngrp = triton.cdiv(nheads, DB_HEADS)
    dB = torch.empty(batch, seqlen, ngrp, ngroups, dstate, device=x.device, dtype=torch.float32)
    xd = _desc3(x, BM)
    sd = TensorDescriptor(dstates, [batch * nchunks * nheads * headdim, dstate], [dstate, 1], [headdim, BN])
    grid = (triton.cdiv(chunk_size, BM) * nvn, batch * nchunks, ngrp)
    with torch.cuda.device(x.device.index):
        _db_kernel[grid](
            xd, sd, B, dt, dA_cumsum, dB, ws, chunk_size, dstate, seqlen, batch, nchunks, nheads,
            B.stride(0), B.stride(1), B.stride(3), dt.stride(0), dt.stride(1), dt.stride(2),
            dA_cumsum.stride(0), dA_cumsum.stride(1), dA_cumsum.stride(2),
            dB.stride(0), dB.stride(1), dB.stride(2),
            ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
            P=headdim, HG=DB_HEADS, BM=BM, BN=BN, num_warps=nw, num_stages=st)
    return dB, ws, nvn


def dc_tma(prev_states, dA_cumsum, dout, C, ngroups):
    """(dC parts (b, l, ceil(h / DC_HEADS), 1, n) fp32, ddA_prev workspace (b, h, c, l, tiles) fp32, n written tiles)
    (module docstring)."""
    require_cuda(dout, "dc_tma")
    batch, nchunks, nheads, headdim, dstate = prev_states.shape
    _, seqlen, _, _ = dout.shape
    _, _, _, chunk_size = dA_cumsum.shape
    BM, BN, nw, st = DC_CFG
    if ngroups != 1 or headdim not in (16, 32, 64, 128) or dstate > 256:
        raise RuntimeError(f"neuronspark.dc_tma: ngroups {ngroups} headdim {headdim} dstate {dstate} (dendritic-layer "
                           "call: 1 / pow2 / <= 256)")
    if dA_cumsum.shape != (batch, nheads, nchunks, chunk_size) or dout.shape != (batch, seqlen, nheads, headdim) \
            or C.shape != (batch, seqlen, ngroups, dstate):
        raise RuntimeError("neuronspark.dc_tma: dA_cumsum / dout / C shapes")
    if prev_states.dtype != dout.dtype:
        raise RuntimeError(f"neuronspark.dc_tma: prev_states {prev_states.dtype} / dout {dout.dtype} must agree")
    if not prev_states.is_contiguous() or C.stride(-1) != 1 or dout.stride(-1) != 1 or dA_cumsum.stride(-1) != 1 \
            or (chunk_size % BM) or (dstate % BN):
        raise RuntimeError(f"neuronspark.dc_tma: operand layouts or chunk {chunk_size} BM {BM} dstate {dstate} BN {BN} "
                           "not supported")
    tile_count, nvn = _ws_tiles(dstate, BN)
    ws = torch.empty(batch, nheads, nchunks, chunk_size, tile_count, device=dout.device, dtype=torch.float32)
    ngrp = triton.cdiv(nheads, DC_HEADS)
    dC = torch.empty(batch, seqlen, ngrp, ngroups, dstate, device=dout.device, dtype=torch.float32)
    od = _desc3(dout, BM)
    sd = TensorDescriptor(prev_states, [batch * nchunks * nheads * headdim, dstate], [dstate, 1], [headdim, BN])
    grid = (triton.cdiv(chunk_size, BM) * nvn, batch * nchunks, ngrp)
    with torch.cuda.device(dout.device.index):
        _dc_kernel[grid](
            od, sd, C, dA_cumsum, dC, ws, chunk_size, dstate, seqlen, batch, nchunks, nheads,
            C.stride(0), C.stride(1), C.stride(3), dA_cumsum.stride(0), dA_cumsum.stride(1), dA_cumsum.stride(2),
            dC.stride(0), dC.stride(1), dC.stride(2),
            ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
            P=headdim, HG=DC_HEADS, BM=BM, BN=BN, num_warps=nw, num_stages=st)
    return dC, ws, nvn


def chunk_states_scan_prefill(B, C, x, dt, dA_cumsum, cb, D, initial_state, keep_states=False, in_place=False):
    """(y (b, l, h, P) in x's dtype, states (b, nc, h, P, N) in C's dtype or ``None``, final_state (b, h, P, N) fp32):
    the chunk states with their passing and the chunk scan of a prefill call in one kernel (module docstring), from
    the carried ``initial_state`` (b, h, P, N) fp32 or bf16, contiguous, or from zero (``None``).  B / C (b, l, 1, N)
    and x (b, l, h, P) bf16 with unit last strides and a contiguous (h, P) part of x (any row and batch strides);
    dt / dA_cumsum (b, h, c, l) contiguous fp32; cb (b, nc, 1, l, l) contiguous fp32; D (h,) contiguous fp32; a
    partial last chunk is supported.  ``keep_states`` also writes the state entering each chunk (the stage tensor of
    the operator tests): the same kernel and the same values of y and of the final state.  ``in_place``: the kernel
    stores the final state in ``initial_state`` in its dtype (an fp32 state is the kernel's carry buffer; a bf16 state
    takes the fp32 final state rounded once, the values of ``initial_state.copy_(final_state)``), and
    ``initial_state`` is the third result."""
    require_cuda(x, "chunk_states_scan_prefill")
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    _, _, ngroups, dstate = B.shape
    BM, BK, BKS, nw, st = CSS_CFG
    if (ngroups != 1 or headdim != 64 or dstate != 128 or chunk % BKS or chunk % BM or BM % BK
            or not (nchunks - 1) * chunk < seqlen <= nchunks * chunk
            or B.shape != (batch, seqlen, 1, dstate) or C.shape != B.shape
            or dt.shape != (batch, nheads, nchunks, chunk) or dA_cumsum.shape != dt.shape
            or cb.shape != (batch, nchunks, 1, chunk, chunk) or tuple(D.shape) != (nheads,)):
        raise RuntimeError(f"neuronspark.chunk_states_scan_prefill: shapes x {tuple(x.shape)} B {tuple(B.shape)} C "
                           f"{tuple(C.shape)} dt {tuple(dt.shape)} cb {tuple(cb.shape)} D {tuple(D.shape)} (ngroups "
                           f"1, P 64, N 128, chunks of a multiple of {max(BM, BKS)} tokens covering the sequence)")
    if x.dtype != torch.bfloat16 or B.dtype != torch.bfloat16 or C.dtype != torch.bfloat16:
        raise RuntimeError("neuronspark.chunk_states_scan_prefill: bf16 x, B and C expected")
    if x.stride(3) != 1 or x.stride(2) != headdim or B.stride(3) != 1 or C.stride(3) != 1:
        raise RuntimeError(f"neuronspark.chunk_states_scan_prefill: x strides {tuple(x.stride())} B strides "
                           f"{tuple(B.stride())} C strides {tuple(C.stride())}")
    for name, t in (("dt", dt), ("dA_cumsum", dA_cumsum), ("cb", cb), ("D", D)):
        if not t.is_contiguous() or t.dtype != torch.float32:
            raise RuntimeError(f"neuronspark.chunk_states_scan_prefill: contiguous fp32 {name} expected, got "
                               f"{t.dtype} strides {tuple(t.stride())}")
    has_init = initial_state is not None
    if has_init and (tuple(initial_state.shape) != (batch, nheads, headdim, dstate)
                     or initial_state.dtype not in (torch.float32, torch.bfloat16)
                     or not initial_state.is_contiguous()):
        raise RuntimeError(f"neuronspark.chunk_states_scan_prefill: initial_state {initial_state.dtype} "
                           f"{tuple(initial_state.shape)} strides {tuple(initial_state.stride())} (contiguous fp32 or "
                           "bf16 (b, h, P, N) expected)")
    if in_place and not has_init:
        raise RuntimeError("neuronspark.chunk_states_scan_prefill: in_place needs the carried initial_state")
    out = torch.empty((batch, seqlen, nheads, headdim), device=x.device, dtype=x.dtype)
    to_out = bool(in_place) and initial_state.dtype != torch.float32
    if in_place and not to_out:
        fin = initial_state                                            # an fp32 state is the carry buffer itself
    else:
        fin = torch.empty((batch, nheads, headdim, dstate), device=x.device, dtype=torch.float32)
    states = (torch.empty((batch, nchunks, nheads, headdim, dstate), device=x.device, dtype=C.dtype)
              if keep_states else None)
    with torch.cuda.device(x.device.index):
        _css_kernel[(nheads, batch)](
            x, B, C, cb, dt, dA_cumsum, D, out, states if keep_states else C, fin,   # (C: not written)
            initial_state if has_init else fin, initial_state if to_out else fin, seqlen, nchunks,
            int(bool(keep_states)), x.stride(0), x.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
            H=nheads, P=headdim, N=dstate, CS=chunk, BM=BM, BK=BK, BKS=BKS, HAS_INIT=has_init, TO_OUT=to_out,
            num_warps=nw, num_stages=st)
    return out, states, (initial_state if in_place else fin)


def dstates_triton(states, dA_cumsum, dout, C, out_dtype):
    """(dstates (b, nc, h, P N) in out_dtype, ws (b, h, nc, P / DST_WS_ROWS) fp32, n_valid = P / DST_WS_ROWS): the
    state gradients of the training backward on a GPU without tensor memory (module docstring), from the forward's
    passed states ``states`` (b, nc, h, P, N) bf16 contiguous, dA_cumsum (b, h, nc, chunk) fp32 contiguous, dout
    (b, l, h, P) bf16 with a contiguous (h, P) part and C (b, l, 1, N) bf16 with unit last stride (any row and batch
    strides).  The operands and results of :func:`neuronspark.ops.gluon.dendritic_dstates.dstates_train`."""
    require_cuda(dout, "dstates_triton")
    batch, nchunks, nheads, headdim, dstate = states.shape
    _, seqlen, _, _ = dout.shape
    chunk = int(dA_cumsum.shape[-1])
    BK, nw, st = DST_CFG
    if (headdim != 64 or dstate != 128 or chunk % BK or nchunks < 2 or not (nchunks - 1) * chunk < seqlen <= nchunks * chunk
            or dout.shape != (batch, seqlen, nheads, headdim) or C.shape != (batch, seqlen, 1, dstate)
            or dA_cumsum.shape != (batch, nheads, nchunks, chunk)):
        raise RuntimeError(f"neuronspark.dstates_triton: shapes states {tuple(states.shape)} dout {tuple(dout.shape)} C "
                           f"{tuple(C.shape)} dA_cumsum {tuple(dA_cumsum.shape)} (P 64, N 128, >= 2 chunks of a multiple "
                           f"of {BK} tokens covering the sequence)")
    if states.dtype != torch.bfloat16 or not states.is_contiguous():
        raise RuntimeError("neuronspark.dstates_triton: contiguous bf16 passed states expected")
    if dout.dtype != torch.bfloat16 or C.dtype != torch.bfloat16 or out_dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError("neuronspark.dstates_triton: bf16 dout / C and an fp32 / bf16 out_dtype expected")
    if dout.stride(3) != 1 or dout.stride(2) != headdim or C.stride(3) != 1:
        raise RuntimeError(f"neuronspark.dstates_triton: dout strides {tuple(dout.stride())} / C strides "
                           f"{tuple(C.stride())}")
    if dA_cumsum.dtype != torch.float32 or not dA_cumsum.is_contiguous():
        raise RuntimeError("neuronspark.dstates_triton: contiguous fp32 dA_cumsum expected")
    dev = dout.device
    nblk = headdim // DST_WS_ROWS
    dstates = torch.empty((batch, nchunks, nheads, headdim * dstate), device=dev, dtype=out_dtype)
    ws = torch.empty((batch, nheads, nchunks, nblk), device=dev, dtype=torch.float32)
    carry = torch.empty((batch, nheads, headdim, dstate), device=dev, dtype=torch.float32)
    with torch.cuda.device(dev.index):
        _dst_kernel[(nheads, batch)](
            dout, C, states, dA_cumsum, dstates, ws, carry, seqlen, nchunks,
            dout.stride(0), dout.stride(1), C.stride(0), C.stride(1),
            H=nheads, P=headdim, N=dstate, CS=chunk, BK=BK, WSR=DST_WS_ROWS, num_warps=nw, num_stages=st)
    return dstates, ws, nblk


# ------------------------------------------------------------------------------------------------ references
# Pure torch: the chunked-scan math in float64 between the kernels' rounding points, which are reproduced
# (an fp32 operand expression rounded to bf16 before a dot is evaluated in fp32 with the kernel's expression order and
# then rounded); outputs in the kernels' dtypes.  Partial last chunks are handled by zero padding (x, B, C, dout = 0
# past seqlen contribute nothing).
LOG2E = 1.4426950408889634


def _exp_f32(t: torch.Tensor) -> torch.Tensor:
    """fp32 ``exp`` in the form the kernels evaluate ``tl.exp`` on fp32 operands: ``exp2(t * log2 e)`` (the fp32
    product, then the base-2 exponential: ``tl.exp`` issues ex2 after its log2(e) multiply).  ``t`` is cast to
    fp32."""
    return torch.exp2(t.float() * LOG2E)


def _ex2ftz_ref(t: torch.Tensor) -> torch.Tensor:
    """:func:`_exp_f32` with results below 2^-126 flushed to zero (the kernels' ``ex2.approx.ftz`` decay)."""
    e = _exp_f32(t)
    return torch.where(e < 2.0 ** -126, torch.zeros_like(e), e)


def _pad_time(t: torch.Tensor, length: int) -> torch.Tensor:
    if int(t.shape[1]) == length:
        return t
    pad = [0, 0] * (t.dim() - 2) + [0, length - int(t.shape[1])]
    return torch.nn.functional.pad(t, pad)


def _chunked(t: torch.Tensor, nchunks: int, chunk: int) -> torch.Tensor:
    """(b, l, ...) -> (b, nchunks, chunk, ...) float64, zero padded"""
    t = _pad_time(t.double(), nchunks * chunk)
    return t.reshape(t.shape[0], nchunks, chunk, *t.shape[2:])


def _forward_states(states_pre: torch.Tensor, dA_last: torch.Tensor) -> torch.Tensor:
    """states entering each chunk: s_0 = 0, s_{c+1} = exp(dA_last[c]) s_c + states_pre[c] (the decay factor in the
    kernels' fp32 exp form); states_pre (b, nc, h, P, N), dA_last (b, h, nc) -> (b, nc, h, P, N) float64"""
    s = torch.zeros_like(states_pre[:, 0], dtype=torch.float64)
    decay = _exp_f32(dA_last).double()
    out = []
    for c in range(states_pre.shape[1]):
        out.append(s)
        s = decay[:, :, c][..., None, None] * s + states_pre[:, c].double()
    return torch.stack(out, dim=1)


def _hi_lo(v: torch.Tensor, seqlen: int) -> torch.Tensor:
    """The fp32 scaled x ``v`` (b, c, l, h, p) as the chunk-state kernel feeds it to the tensor cores: zero at the rows
    past ``seqlen`` (whatever dt holds there), hi = bf16(v), lo = bf16(v - hi), returned as hi + lo in float64."""
    nchunks, chunk = v.shape[1], v.shape[2]
    live = (torch.arange(nchunks * chunk, device=v.device) < seqlen).reshape(1, nchunks, chunk, 1, 1)
    v = torch.where(live, v, 0.0)
    hi = v.to(torch.bfloat16)
    return hi.double() + (v - hi.float()).to(torch.bfloat16).double()


def csp_fused_ref(B, x, dt, dA_cumsum, out_dtype):
    """The chunk states and their passing with the chunk-state kernel's operands (``chunk_states_train``:
    ``scale = exp(min(dA_last - dA_l, 0)) dt_l`` in fp32, the fp32 ``x_l scale_l`` as its two bf16 parts, see
    :func:`_hi_lo`): states_pre[c] = sum_{l in c} (x_l scale_l) B_l^T (float64 sums), then the passing recurrence;
    returns (states_pre fp32, states in out_dtype)."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)                                   # (b, c, l, h, p)
    Bc = _chunked(B[:, :, 0], nchunks, chunk).float()                  # (b, c, l, n) bf16-exact fp32
    dA = dA_cumsum.float()                                             # (b, h, c, l)
    scale = _exp_f32(torch.clamp_max(dA[..., -1:] - dA, 0.0)) * dt.float()        # (b, h, c, l) fp32
    xs = _hi_lo(xc.float() * scale.permute(0, 2, 3, 1)[..., None], x.shape[1])       # (b, c, l, h, p)
    states_pre = torch.einsum("bclhp,bcln->bchpn", xs, Bc.double())
    states = _forward_states(states_pre.float(), dA[..., -1])
    return states_pre.float(), states.to(out_dtype)


def csp_prefill_ref(B, x, dt, dA_cumsum, initial_state, out_dtype):
    """Reference of the prefill chunk states (``ops.gluon.dendritic_chunk_states.chunk_states_prefill``), with the
    kernel's expressions and rounding points::

        chunk state:    scale_l = exp(min(dA_last - dA_l, 0)) dt_l                                   fp32
                        chunk_state[c] = sum_{l in c} hilo(x_l scale_l) B_l^T                          fp32
        state passing:  s_0 = initial_state,  states[c] = out_dtype(s_c),
                        s_{c+1} = exp(dA_last[c]) s_c + chunk_state[c]                                 fp32
        final_state = s_nchunks (fp32)

    ``dA_last[c] = dA_cumsum[:, :, c, -1]``; ``exp`` in the kernels' fp32 form (:func:`_exp_f32`); ``hilo`` the two bf16
    parts of the fp32 product (:func:`_hi_lo`); the sums of the dot
    and of each passing step are accumulated in float64 and rounded once to fp32 (the kernels' fp32 dot / fma order is
    the rule class).  Returns (states (b, nc, h, P, N) in out_dtype, final_state (b, h, P, N) fp32).  No kernel; any
    device."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)                                   # (b, c, l, h, p) float64
    Bc = _chunked(B[:, :, 0], nchunks, chunk).float()                  # (b, c, l, n) bf16-exact fp32
    dA = dA_cumsum.float()                                             # (b, h, c, l)
    scale = _exp_f32(torch.clamp_max(dA[..., -1:] - dA, 0.0)) * dt.float()        # (b, h, c, l) fp32
    xs = _hi_lo(xc.float() * scale.permute(0, 2, 3, 1)[..., None], x.shape[1])       # (b, c, l, h, p)
    chunk_states = torch.einsum("bclhp,bcln->bchpn", xs, Bc.double()).float()         # the fp32 chunk states
    decay = _exp_f32(dA[..., -1])                                      # (b, h, c) fp32
    s = initial_state.float()
    entering = []
    for c in range(nchunks):
        entering.append(s.to(out_dtype))
        s = (decay[:, :, c].double()[..., None, None] * s.double() + chunk_states[:, c].double()).float()
    return torch.stack(entering, dim=1), s


def db_tma_ref(x, dt, dA_cumsum, dstates, B, ngroups):
    """float64 reference of ``db_tma`` after its reductions: returns
    (dB (b, l, 1, n) fp32 = sum over heads, ddA_next (b, h, c, l) fp32 = the workspace summed over its tiles, slot
    l = sum_n db_h[l - 1, n] B[l - 1, n] for l >= 1 and 0 at l = 0)."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)                                   # (b, c, l, h, p)
    Bc = _chunked(B[:, :, 0], nchunks, chunk)                          # (b, c, l, n)
    dA = dA_cumsum.double()
    scale = torch.exp(torch.clamp_max(dA[..., -1:] - dA, 0.0)) * dt.double()          # (b, h, c, l)
    dbh = torch.einsum("bclhp,bchpn,bhcl->bhcln", xc, dstates.double(), scale)       # per head
    dB = dbh.sum(1).reshape(batch, nchunks * chunk, 1, -1)[:, :seqlen]
    t = (dbh * Bc[:, None]).sum(-1)                                    # (b, h, c, l)
    nxt = torch.zeros_like(t)
    nxt[..., 1:] = t[..., :-1]
    return dB.float(), nxt.float()


def dc_tma_ref(prev_states, dA_cumsum, dout, C, ngroups):
    """float64 reference of ``dc_tma`` after its reductions: returns
    (dC (b, l, 1, n) fp32 = sum over heads of (dout_h prev_states_h) exp(dA_l), ddA_prev (b, h, c, l) fp32 =
    sum_n dc_h[l, n] C[l, n])."""
    batch, nchunks, nheads, headdim, dstate = prev_states.shape
    _, seqlen, _, _ = dout.shape
    chunk = dA_cumsum.shape[-1]
    do = _chunked(dout, nchunks, chunk)                                # (b, c, l, h, p)
    Cc = _chunked(C[:, :, 0], nchunks, chunk)                          # (b, c, l, n)
    dch = torch.einsum("bclhp,bchpn,bhcl->bhcln", do, prev_states.double(), torch.exp(dA_cumsum.double()))
    dC = dch.sum(1).reshape(batch, nchunks * chunk, 1, -1)[:, :seqlen]
    return dC.float(), (dch * Cc[:, None]).sum(-1).float()
