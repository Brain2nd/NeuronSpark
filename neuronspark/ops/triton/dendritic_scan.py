"""dendritic-layer chunk scan kernels: the chunk-scan forward with TMA loads (inference prefill calls that end in a
partial chunk; the arithmetic reference of the Gluon forward), the chunk scan's input backward of GPUs without tensor
memory, the ddA assembly of the training backward (its intra-chunk pieces are the Gluon
:mod:`neuronspark.ops.gluon.dendritic_dda`) and the float64 references of the chunk scan's forward and input backward
(on a datacenter Blackwell GPU the training kernels of both are Gluon:
:mod:`neuronspark.ops.gluon.dendritic_chunk_scan_fwd` / :mod:`neuronspark.ops.gluon.dendritic_chunk_scan_dx`).

Internal pieces (not registry ops), all for the dendritic-layer call of the SSD scan (ngroups 1, D of shape (nheads,),
no z, no seq_idx, dstate <= 128, headdim a power of two):

* ``chunk_scan_fwd_tma(cb, x, dt, dA_cumsum, C, states, D) -> out`` (b, l, h, P) in x's dtype, per chunk::

      out[m] = exp(dA_m) C_m states^T + sum_{k <= m} bf16(CB[m, k] exp(min(dA_m - dA_k, 0)) dt_k) x_k + D x_m

  rounded once to x's dtype; C[m] (1, BM, N), states_h (P, N), CB[m, k] (BM, BK) and x_h[k] (1, BK, P) are loaded
  through TMA descriptors, the k tiles run up to the diagonal under the causal mask.
* ``chunk_scan_dx_triton(x, dt, dA_cumsum, B, CB, dout, dstates, D, dx) -> (dx, ddt, dD)``: the chunk scan's input
  backward on the GB10 as a Triton kernel without tcgen05 / tensor memory (the operands, results and expressions of
  :func:`neuronspark.ops.gluon.dendritic_chunk_scan_dx.chunk_scan_dx_gluon`, its module docstring), per chunk::

      acc[m] = sum_{k >= m} bf16(CB[k, m] ex2ftz(min(dA_k - dA_m, 0) log2 e)) dout_k
               + exp(min(dA_last - dA_m, 0)) (B_m . dstates^T)
      dx[m]  = acc[m] dt_m + D dout_m (rounded once),   ddt[m] = sum_p acc[m, p] x[m, p],   dD = sum dout x

  One program per (block of 64 rows m, chunk, head): the inter-chunk product, the intra-chunk sum over the K steps of
  64 tokens from the diagonal to the chunk's end (accumulated from zero, the causal mask on the diagonal step), their
  sum, dx, the ddt row sums and the dD row partials (one reduction after the kernel).  Full chunks only.
* ``dda_triton(x, dt, dA_cumsum, dout, cb) -> (dCB head-split partials, V)``: the intra-chunk dCB / ddA pieces on
  the GB10 as a Triton kernel without tcgen05 / tensor memory (the operands, results and expressions of
  :func:`neuronspark.ops.gluon.dendritic_dda.dda_gluon`, its module docstring, with the exponent of every element)::

      g_h[m, n]   = (dout_h[m] . x_h[n]) dt[n] exp(min(dA[m] - dA[n], 0))
      dCB_s[m, n] = sum_{h in split s} g_h[m, n]  (n <= m),      T_h[m, n] = g_h[m, n] CB[m, n]  (n < m)
      V_h         = per 32 x 32 sub-tile of the chunk: rs[m] = sum_n T_h[m, n], cs[n] = sum_m T_h[m, n]

  One program per (64 x 64 tile of the chunk, chunk, head split): the heads of the split in order, the dCB tile in
  registers.
* ``dda_asm(v) -> ddA_intra`` (b, h, c, chunk) fp32: ddA[k] = sum_{m >= k} sum_{n < k} T[m, n] from the V grid of the
  dda kernel.

Numerics: one bf16 rounding of the weighted CB tile before its dot (fp32 accumulation), fp32 elementwise; the ddA
partial sums are fp32-rounding class.  Checked with the per-operator tolerance rule of :mod:`neuronspark.utils.testing`
against the references below.

Launch constants: forward (BM 64, BK 32, 4 warps, 3 stages); the input backward (BM 64, BK 64, 4 warps, 1 stage); the
dCB / ddA pieces (tiles of 64, DDA_NSPLIT 6 head splits, 4 warps, 1 stage); the ddA assembly 1 warp over the (BS 32,
NB 8) V grid.
TMA descriptors: sm_90+.
"""
from __future__ import annotations

import contextlib
import math
from typing import Iterator

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from neuronspark.ops.triton import require_cuda
from neuronspark.ops.triton._ptx import _ex2ftz
from neuronspark.ops.triton.dendritic_states import _chunked, _desc3, _ex2ftz_ref, _exp_f32

__all__ = [
    "FWD_CFG", "DX_CFG", "DDA_BS", "DDA_NB", "DDA_ASM_WARPS", "DDA_CFG", "DDA_NSPLIT",
    "chunk_scan_fwd_tma", "chunk_scan_dx_triton", "dda_triton", "dda_asm",
    "chunk_scan_fwd_tma_ref", "chunk_scan_dx_ref", "dda_ref", "ssd_forward_ref", "softplus_ref",
]

# ------------------------------------------------------------------------------------------------ launch constants
FWD_CFG = (64, 32, 4, 3)            # BM, BK, num_warps, num_stages
DX_CFG = (64, 64, 4, 1)             # chunk_scan_dx_triton: BM, BK (== BM), num_warps, num_stages
DDA_BS, DDA_NB = 32, 8              # the V grid of the assembly: sub-tile edge, sub-tiles per chunk side (chunk = BS NB)
DDA_CFG = (64, 4, 1)                # dda_triton: tile edge (rows m / columns n), num_warps, num_stages
DDA_NSPLIT = 6                      # dda_triton: head splits per (b, c), the split axis of the dCB partials
DDA_ASM_WARPS = 1



# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _dda_asm_kernel(V, OUT, svb, svh, svc, sob, soh, soc, BS: tl.constexpr, NB: tl.constexpr):
    """Per (head, chunk, batch), V layout tile = I * NB + J: every load issued first (the (NB, NB, BS) row-sum and
    column-sum grids of the lower tiles), one (NB, BS) store; for k in block K,
        ddA[k] = suffix(RS_K)[k] - suffix(cs(K, K))[k] + exclusive_prefix(sum_{I > K} cs(I, K))[k]
                 + sum_{I > K > J} total(I, J),
    RS_K = sum_{J <= K} rs(K, J), cs(K, K) the diagonal tile's column sums, suffix(v)[k] = sum_{j >= k} v[j];
    = sum_{m >= k} sum_{n < k} T[m, n] (the intra-chunk ddA)."""
    h = tl.program_id(0)
    c = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, BS)
    kb = tl.arange(0, NB)
    i3 = kb[:, None, None]
    j3 = kb[None, :, None]
    low = (j3 <= i3) & (r[None, None, :] >= 0)
    gb = V + b * svb + h * svh + c * svc + (i3 * NB + j3) * (2 * BS) + r[None, None, :]
    R3 = tl.load(gb, mask=low, other=0.)                       # rs(I, J)[m]
    C3 = tl.load(gb + BS, mask=low, other=0.)                  # cs(I, J)[n]
    o2 = kb[:, None] * BS + r[None, :]
    RS = tl.sum(R3, axis=1)                                    # (K = I, m): rows of block K over all n < m
    csd = tl.sum(tl.where(i3 == j3, C3, 0.), axis=0)           # (K = J, n): the diagonal tile's column sums
    CSb = tl.sum(tl.where(i3 > j3, C3, 0.), axis=0)            # (K = J, n): column sums of the tiles below
    tot = tl.sum(R3, axis=2)                                   # (I, J) tile totals
    k3 = kb[:, None, None]
    strad = tl.sum(tl.sum(tl.where((j3 > k3) & (k3 > kb[None, None, :]), tot[None, :, :], 0.), axis=2), axis=1)
    o = (tl.cumsum(RS, axis=1, reverse=True) - tl.cumsum(csd, axis=1, reverse=True)
         + (tl.cumsum(CSb, axis=1) - CSb) + strad[:, None])
    tl.store(OUT + b * sob + h * soh + c * soc + o2, o)


@triton.jit
def _fwd_kernel(CBD, XD, X, OUT, DT, DA, CD, SD, D,
                CS, T, NB, NC,
                sxb, sxl, sxh, sob, sol, soh, stb, sth, stc, sab, sah, sac,
                H: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # program: rows [r0, r0 + BM) of chunk c of batch b, head h -- the inter-chunk read of the entering state plus the
    # causal intra-chunk sum, the D skip, one rounding to x's dtype
    b = tl.program_id(1) % NB
    c = tl.program_id(1) // NB
    h = tl.program_id(2)
    r0 = tl.program_id(0) * BM
    rows = r0 + tl.arange(0, BM)
    cols = tl.arange(0, P)
    t0 = c * CS
    n_valid = tl.minimum(CS, T - t0)
    b64 = b.to(tl.int64)                          # int32 descriptor coordinates; int64 pointer offsets
    da_base = DA + b64 * sab + c * sac + h * sah
    dt_base = DT + b64 * stb + c * stc + h * sth
    da_r = tl.load(da_base + rows, mask=rows < CS, other=0.0).to(tl.float32)
    # inter-chunk: exp(dA_r) C_r . S_h
    c_rows = CD.load([b, t0 + r0, 0]).reshape(BM, N)
    s_h = SD.load([((b * NC + c) * H + h) * P, 0])
    acc = tl.dot(c_rows, tl.trans(s_h)) * tl.exp(da_r)[:, None]
    # intra-chunk: sum over source positions k <= r of bf16(CB[r, k] exp(min(dA_r - dA_k, 0)) dt_k) x_k
    kk = tl.arange(0, BK)
    cb_row = (b * NC + c) * CS + r0
    k_end = tl.minimum(r0 + BM, n_valid)
    for k0 in range(0, k_end, BK):
        w = CBD.load([cb_row, k0])
        da_k = tl.load(da_base + k0 + kk, mask=kk < CS - k0, other=0.0).to(tl.float32)
        dt_k = tl.load(dt_base + k0 + kk, mask=kk < CS - k0, other=0.0).to(tl.float32)
        w = w * tl.exp(tl.minimum(da_r[:, None] - da_k[None, :], 0.0))
        w = w * dt_k[None, :]
        w = tl.where(rows[:, None] >= (k0 + kk)[None, :], w, 0.0).to(X.dtype.element_ty)
        x_k = XD.load([b, t0 + k0, h * P]).reshape(BK, P)
        acc += tl.dot(w, x_k)
    live = (rows[:, None] < n_valid) & (cols[None, :] < P)
    x_r = tl.load(X + b64 * sxb + (t0 + rows)[:, None] * sxl + h * sxh + cols[None, :], mask=live,
                  other=0.0).to(tl.float32)
    acc += x_r * tl.load(D + h).to(tl.float32)
    tl.store(OUT + b64 * sob + (t0 + rows)[:, None] * sol + h * soh + cols[None, :], acc, mask=live)


@triton.jit
def _dx_kernel(X, DO, B, CB, DST, DT, DA, D, DX, DDT, DDW, NB, nchunks,
               sxb, sxl, sdb, sdl, sbb, sbl, sob, sol,
               H: tl.constexpr, P: tl.constexpr, N: tl.constexpr, CS: tl.constexpr, BM: tl.constexpr,
               BK: tl.constexpr):
    # program: rows [m0, m0 + BM) of chunk c of batch row b, head h (the expressions of the Gluon input backward):
    # the inter-chunk product, the causal intra-chunk sum over the K steps from the diagonal to the chunk's end
    # (accumulated from zero), their sum, dx rounded once, the ddt row sums and the dD row partials
    m0 = tl.program_id(0) * BM
    b = (tl.program_id(1) % NB).to(tl.int64)
    c = tl.program_id(1) // NB
    h = tl.program_id(2)
    mm = m0 + tl.arange(0, BM)
    kk = tl.arange(0, BK)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    t0 = c * CS
    tm = (t0 + mm).to(tl.int64)
    base = ((b * H + h) * nchunks + c) * CS
    da_m = tl.load(DA + base + mm)
    # inter-chunk: B_m . dstates_c^T
    b_rows = tl.load(B + b * sbb + tm[:, None] * sbl + nn[None, :])
    dst = tl.load(DST + (((b * nchunks + c) * H + h) * P + pp[:, None]) * N + nn[None, :])
    inter = tl.dot(b_rows, tl.trans(dst))
    # intra-chunk: sum_{k >= m} bf16(CB[k, m] ex2ftz(min(dA_k - dA_m, 0) log2 e)) dout_k
    cb_base = CB + ((b * nchunks + c) * CS) * CS
    dorow = DO + b * sdb + h * P
    acc = tl.zeros([BM, P], tl.float32)
    for k0 in range(m0, CS, BK):
        ks = k0 + kk
        w = tl.load(cb_base + ks[:, None] * CS + mm[None, :])          # (BK, BM): CB[k, m]
        da_k = tl.load(DA + base + ks)
        w = w * _ex2ftz(tl.minimum(da_k[:, None] - da_m[None, :], 0.0) * 1.4426950408889634)
        w = tl.where(ks[:, None] >= mm[None, :], w, 0.0).to(DO.dtype.element_ty)
        do_k = tl.load(dorow + (t0 + ks).to(tl.int64)[:, None] * sdl + pp[None, :])
        acc = tl.dot(tl.trans(w), do_k, acc)
    da_last = tl.load(DA + base + (CS - 1))
    acc = acc + inter * tl.exp(tl.minimum(da_last - da_m, 0.0))[:, None]
    dt_m = tl.load(DT + base + mm)
    d_h = tl.load(D + h).to(tl.float32)
    do_m = tl.load(dorow + tm[:, None] * sdl + pp[None, :]).to(tl.float32)
    x_m = tl.load(X + b * sxb + h * P + tm[:, None] * sxl + pp[None, :]).to(tl.float32)
    dx = acc * dt_m[:, None] + do_m * d_h
    tl.store(DX + b * sob + h * P + tm[:, None] * sol + pp[None, :], dx.to(DX.dtype.element_ty))
    tl.store(DDT + base + mm, tl.sum(acc * x_m, axis=1))
    tl.store(DDW + base + mm, tl.sum(do_m * x_m, axis=1))


@triton.jit
def _dda_kernel(X, DO, DT, DA, CB, V, DCBP, NBATCH, nchunks, sxb, sxl, sdb, sdl,
                H: tl.constexpr, P: tl.constexpr, CS: tl.constexpr, BT: tl.constexpr, HPS: tl.constexpr,
                NSPLIT: tl.constexpr, SUB: tl.constexpr, NB: tl.constexpr):
    # program: tile (I, J) of BT rows m / columns n of chunk c of batch row b, the heads of split s (the expressions
    # of the Gluon dda kernel with the exponent of every element): per head g = dout_I x_J^T, its scaling, the split's
    # dCB sum in head order from zero, T = g CB below the diagonal and its sub-tile row / column sums.  A tile above
    # the diagonal stores its zero dCB tile.
    MT: tl.constexpr = CS // BT
    NS: tl.constexpr = BT // SUB
    I = tl.program_id(0) // MT
    J = tl.program_id(0) % MT
    b = (tl.program_id(1) % NBATCH).to(tl.int64)
    c = tl.program_id(1) // NBATCH
    s = tl.program_id(2)
    lr = tl.arange(0, BT)
    mm = I * BT + lr
    nn = J * BT + lr
    pp = tl.arange(0, P)
    out = DCBP + (((b * nchunks + c) * NSPLIT + s) * CS + mm[:, None]) * CS + nn[None, :]
    dcb = tl.zeros([BT, BT], tl.float32)
    if J <= I:
        t0 = c * CS
        tm = (t0 + mm).to(tl.int64)
        tn = (t0 + nn).to(tl.int64)
        cbt = tl.load(CB + ((b * nchunks + c) * CS + mm[:, None]) * CS + nn[None, :])
        low = nn[None, :] <= mm[:, None]
        strict = nn[None, :] < mm[:, None]
        for h in range(s * HPS, tl.minimum(s * HPS + HPS, H)):
            base = ((b * H + h) * nchunks + c) * CS
            do_m = tl.load(DO + b * sdb + tm[:, None] * sdl + h * P + pp[None, :])
            x_n = tl.load(X + b * sxb + tn[:, None] * sxl + h * P + pp[None, :])
            g = tl.dot(do_m, tl.trans(x_n))
            da_m = tl.load(DA + base + mm)
            da_n = tl.load(DA + base + nn)
            dt_n = tl.load(DT + base + nn)
            g = g * dt_n[None, :] * tl.exp(tl.minimum(da_m[:, None] - da_n[None, :], 0.0))
            dcb += tl.where(low, g, 0.0)
            tt = tl.where(strict, g * cbt, 0.0)
            vb = V + ((b * H + h) * nchunks + c) * (NB * NB * 2 * SUB)
            for q in tl.static_range(NS):
                # rs of the sub-tiles of column block q (every row m), cs of the sub-tiles of row block q (every n)
                rs = tl.sum(tl.where((lr // SUB == q)[None, :], tt, 0.0), axis=1)
                tl.store(vb + ((I * NS + lr // SUB) * NB + (J * NS + q)) * (2 * SUB) + lr % SUB, rs)
                cs = tl.sum(tl.where((lr // SUB == q)[:, None], tt, 0.0), axis=0)
                tl.store(vb + ((I * NS + q) * NB + (J * NS + lr // SUB)) * (2 * SUB) + SUB + lr % SUB, cs)
    tl.store(out, dcb)


# ------------------------------------------------------------------------------------------------ launchers
def dda_asm(v):
    """The intra-chunk ddA (batch, nheads, nchunks, chunk) fp32 from the V grid of ``gluon.dendritic_dda.dda_gluon``."""
    BS, NB = DDA_BS, DDA_NB
    batch, nheads, nchunks, _ = v.shape
    out = torch.empty((batch, nheads, nchunks, BS * NB), dtype=torch.float32, device=v.device)
    with torch.cuda.device(v.device.index):
        _dda_asm_kernel[(nheads, nchunks, batch)](
            v, out, v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1), out.stride(2),
            BS=BS, NB=NB, num_warps=DDA_ASM_WARPS)
    return out


def chunk_scan_fwd_tma(cb, x, dt, dA_cumsum, C, states, D):
    """out (batch, seqlen, nheads, headdim) in x's dtype: the chunk-scan forward of the module docstring for the
    dendritic-layer call (ngroups 1, D (nheads,), no gate). cb (b, nc, 1, chunk, chunk) fp32
    contiguous; x (b, l, h, P) with a contiguous (h, P) part; dt / dA_cumsum (b, h, nc, chunk) with unit last stride; C
    (b, l, 1, N) with unit last stride; states (b, nc, h, P, N) contiguous in C's dtype; D (h,) contiguous. Partial last
    chunks are
    supported (rows past seqlen are the descriptors' zero fill and are not stored)."""
    require_cuda(x, "chunk_scan_fwd_tma")
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = C.shape
    BM, BK, nw, st = FWD_CFG
    if ngroups != 1 or dstate > 128 or headdim not in (16, 32, 64, 128):
        raise RuntimeError(f"neuronspark.chunk_scan_fwd_tma: ngroups {ngroups} dstate {dstate} headdim {headdim} "
                           "(dendritic-layer call: 1 / <= 128 / pow2)")
    if C.shape != (batch, seqlen, ngroups, dstate):
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: C shape")
    if cb.shape != (batch, nchunks, ngroups, chunk_size, chunk_size) or cb.dtype != torch.float32:
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: cb must be fp32 (batch, nchunks, 1, chunk, chunk)")
    if dt.shape != (batch, nheads, nchunks, chunk_size) or dA_cumsum.shape != dt.shape:
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: dt / dA_cumsum shapes")
    if states.shape != (batch, nchunks, nheads, headdim, dstate):
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: states shape")
    if states.dtype != C.dtype or D is None or D.dim() != 1 or D.stride(-1) != 1:
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: states in C's dtype and D (nheads,) contiguous expected "
                           "(the dendritic-layer call)")
    if (chunk_size % BM) or (BM % BK) or C.stride(-1) != 1 or not cb.is_contiguous() or not states.is_contiguous():
        raise RuntimeError(f"neuronspark.chunk_scan_fwd_tma: chunk {chunk_size} BM {BM} BK {BK} or operand layouts not "
                           "supported")
    if dt.stride(-1) != 1 or dA_cumsum.stride(-1) != 1 or x.stride(-1) != 1:
        raise RuntimeError("neuronspark.chunk_scan_fwd_tma: unit last strides of dt / dA_cumsum / x expected")
    out = torch.empty(batch, seqlen, nheads, headdim, device=x.device, dtype=x.dtype)
    cd = TensorDescriptor(C, [batch, seqlen, dstate], [C.stride(0), C.stride(1), 1], [1, BM, dstate])
    sd = TensorDescriptor(states, [batch * nchunks * nheads * headdim, dstate], [dstate, 1], [headdim, dstate])
    cbd = TensorDescriptor(cb, [batch * nchunks * chunk_size, chunk_size], [chunk_size, 1], [BM, BK])
    xd = _desc3(x, BK)
    grid = (triton.cdiv(chunk_size, BM), batch * nchunks, nheads)
    with torch.cuda.device(x.device.index):
        _fwd_kernel[grid](
            cbd, xd, x, out, dt, dA_cumsum, cd, sd, D,
            chunk_size, seqlen, batch, nchunks,
            x.stride(0), x.stride(1), x.stride(2), out.stride(0), out.stride(1), out.stride(2),
            dt.stride(0), dt.stride(1), dt.stride(2), dA_cumsum.stride(0), dA_cumsum.stride(1), dA_cumsum.stride(2),
            H=nheads, P=headdim, N=dstate, BM=BM, BK=BK, num_warps=nw, num_stages=st)
    return out


def chunk_scan_dx_triton(x, dt, dA_cumsum, B, CB, dout, dstates, D, dx=None):
    """(dx (written into ``dx`` when given), ddt (b, h, c, chunk) fp32, dD (h,) in D's dtype): the chunk scan's input
    backward on a GPU without tensor memory (module docstring).  The operands and results of
    :func:`neuronspark.ops.gluon.dendritic_chunk_scan_dx.chunk_scan_dx_gluon`: x / dout (b, l, h, P) bf16 with a
    contiguous (h, P) part, B (b, l, 1, N) bf16 with unit last stride (any row and batch strides), dt / dA_cumsum
    (b, h, nc, chunk) fp32 contiguous, CB (b, nc, 1, chunk, chunk) fp32 contiguous, dstates (b, nc, h, P, N) bf16
    contiguous, D (h,) fp32 contiguous.  Full chunks only (l % chunk == 0); otherwise it raises."""
    require_cuda(x, "chunk_scan_dx_triton")
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    _, _, ngroups, dstate = B.shape
    BM, BK, nw, st = DX_CFG
    if (ngroups != 1 or seqlen % chunk or seqlen != nchunks * chunk or chunk % BM or BM != BK or headdim != 64
            or dstate != 128 or B.shape != (batch, seqlen, 1, dstate) or dt.shape != (batch, nheads, nchunks, chunk)
            or dA_cumsum.shape != dt.shape or tuple(D.shape) != (nheads,)):
        raise RuntimeError(f"neuronspark.chunk_scan_dx_triton: shapes x {tuple(x.shape)} B {tuple(B.shape)} dt "
                           f"{tuple(dt.shape)} dA_cumsum {tuple(dA_cumsum.shape)} D {tuple(D.shape)} (ngroups 1, P 64, "
                           f"N 128, full chunks only, of a multiple of {BM} tokens)")
    if x.dtype != torch.bfloat16 or dout.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise RuntimeError("neuronspark.chunk_scan_dx_triton: bf16 x, dout and B expected")
    for t, name in ((x, "x"), (dout, "dout")):
        if t.shape != (batch, seqlen, nheads, headdim) or t.stride(3) != 1 or t.stride(2) != headdim:
            raise RuntimeError(f"neuronspark.chunk_scan_dx_triton: {name} shape / strides {tuple(t.shape)} "
                               f"{tuple(t.stride())}")
    if B.stride(3) != 1:
        raise RuntimeError(f"neuronspark.chunk_scan_dx_triton: B strides {tuple(B.stride())}")
    if CB.shape != (batch, nchunks, 1, chunk, chunk) or not CB.is_contiguous() or CB.dtype != torch.float32:
        raise RuntimeError("neuronspark.chunk_scan_dx_triton: contiguous fp32 CB (b, nc, 1, chunk, chunk) expected")
    if (dstates.shape != (batch, nchunks, nheads, headdim, dstate) or not dstates.is_contiguous()
            or dstates.dtype != torch.bfloat16):
        raise RuntimeError("neuronspark.chunk_scan_dx_triton: contiguous bf16 dstates (b, nc, h, P, N) expected")
    for name, t in (("dt", dt), ("dA_cumsum", dA_cumsum), ("D", D)):
        if not t.is_contiguous() or t.dtype != torch.float32:
            raise RuntimeError(f"neuronspark.chunk_scan_dx_triton: contiguous fp32 {name} expected, got {t.dtype} "
                               f"strides {tuple(t.stride())}")
    dev = x.device
    if dx is None:
        dx = torch.empty(batch, seqlen, nheads, headdim, device=dev, dtype=x.dtype)
    elif dx.shape != x.shape or dx.dtype != x.dtype or dx.stride(3) != 1 or dx.stride(2) != headdim:
        raise RuntimeError(f"neuronspark.chunk_scan_dx_triton: dx buffer {tuple(dx.shape)} {tuple(dx.stride())}")
    ddt = torch.empty(batch, nheads, nchunks, chunk, device=dev, dtype=torch.float32)
    ddw = torch.empty(batch, nheads, nchunks, chunk, device=dev, dtype=torch.float32)
    grid = (chunk // BM, batch * nchunks, nheads)
    with torch.cuda.device(dev.index):
        _dx_kernel[grid](
            x, dout, B, CB, dstates, dt, dA_cumsum, D, dx, ddt, ddw, batch, nchunks,
            x.stride(0), x.stride(1), dout.stride(0), dout.stride(1), B.stride(0), B.stride(1),
            dx.stride(0), dx.stride(1),
            H=nheads, P=headdim, N=dstate, CS=chunk, BM=BM, BK=BK, num_warps=nw, num_stages=st)
    dD32 = ddw.sum(dim=(0, 2, 3))
    return dx, ddt, (dD32 if D.dtype == torch.float32 else dD32.to(D.dtype))


def dda_triton(x, dt, dA_cumsum, dout, cb):
    """(dCB head-split partials (b, nc, DDA_NSPLIT, 1, chunk, chunk) fp32, V (b, h, nc, DDA_NB DDA_NB 2 DDA_BS) fp32):
    the intra-chunk dCB / ddA pieces on a GPU without tensor memory (module docstring).  The operands and results of
    :func:`neuronspark.ops.gluon.dendritic_dda.dda_gluon`: x / dout (b, l, h, P) bf16 with a contiguous (h, P) part
    (any row and batch strides), dt / dA_cumsum (b, h, nc, chunk) fp32 contiguous, cb (b, nc, 1, chunk, chunk) fp32
    contiguous.  Full chunks of DDA_BS DDA_NB tokens only.  The sub-tiles of V above the diagonal of a chunk that lie
    in a tile above it are not written (``dda_asm`` does not read them)."""
    require_cuda(x, "dda_triton")
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    BT, nw, st = DDA_CFG
    if (headdim != 64 or chunk != DDA_BS * DDA_NB or chunk % BT or BT % DDA_BS or seqlen != nchunks * chunk
            or dout.shape != x.shape or tuple(dA_cumsum.shape) != tuple(dt.shape)
            or tuple(dt.shape[:2]) != (batch, nheads) or tuple(cb.shape) != (batch, nchunks, 1, chunk, chunk)):
        raise RuntimeError(f"neuronspark.dda_triton: shapes x {tuple(x.shape)} dout {tuple(dout.shape)} dt "
                           f"{tuple(dt.shape)} cb {tuple(cb.shape)} (P 64, full chunks of {DDA_BS * DDA_NB})")
    if x.dtype != torch.bfloat16 or dout.dtype != torch.bfloat16:
        raise RuntimeError("neuronspark.dda_triton: bf16 x / dout expected")
    for name, t in (("x", x), ("dout", dout)):
        if t.stride(3) != 1 or t.stride(2) != headdim:
            raise RuntimeError(f"neuronspark.dda_triton: {name} strides {tuple(t.stride())}")
    if (dt.dtype != torch.float32 or dA_cumsum.dtype != torch.float32 or cb.dtype != torch.float32
            or not dt.is_contiguous() or not dA_cumsum.is_contiguous() or not cb.is_contiguous()):
        raise RuntimeError("neuronspark.dda_triton: contiguous fp32 dt / dA_cumsum / cb expected")
    dev = x.device
    hps = -(-nheads // DDA_NSPLIT)
    v = torch.empty((batch, nheads, nchunks, DDA_NB * DDA_NB * 2 * DDA_BS), dtype=torch.float32, device=dev)
    dcbp = torch.empty((batch, nchunks, DDA_NSPLIT, 1, chunk, chunk), dtype=torch.float32, device=dev)
    mt = chunk // BT
    with torch.cuda.device(dev.index):
        _dda_kernel[(mt * mt, batch * nchunks, DDA_NSPLIT)](
            x, dout, dt, dA_cumsum, cb, v, dcbp, batch, nchunks,
            x.stride(0), x.stride(1), dout.stride(0), dout.stride(1),
            H=nheads, P=headdim, CS=chunk, BT=BT, HPS=hps, NSPLIT=DDA_NSPLIT, SUB=DDA_BS, NB=DDA_NB,
            num_warps=nw, num_stages=st)
    return dcbp, v


# ------------------------------------------------------------------------------------------------ references
# Pure torch.  The piece references (``chunk_scan_fwd_tma_ref``, ``chunk_scan_dx_ref``, ``dda_ref``) evaluate the
# chunked scan in float64 between the kernels' rounding points, which they reproduce: the masked fp32 operand tile that
# a kernel rounds to bf16 before its dot is evaluated in fp32 with the kernel's expression order (the decay ``tl.exp``
# as ``exp2(t * log2 e)``, see ``dendritic_states._exp_f32``) and rounded the same way.  ``ssd_forward_ref`` is the
# float32 differentiable whole-forward math without the kernels' internal roundings; its forward runs in IEEE float32
# whatever the caller's autocast and TF32 settings.
def _tril(chunk: int, device) -> torch.Tensor:
    i = torch.arange(chunk, device=device)
    return i[:, None] >= i[None, :]


def chunk_scan_fwd_tma_ref(cb, x, dt, dA_cumsum, C, states, D):
    """Reference of ``chunk_scan_fwd_tma`` (``_fwd_kernel``'s expressions): out[m] = exp(dA_m) C_m states_c^T
    + sum_{k <= m} P[m, k] x_k + D x_m with the dot operand P = bf16(where(m >= k, (CB[m, k] exp(min(dA_m - dA_k, 0)))
    dt_k, 0)) formed in fp32 as the kernel forms it (``cb *= exp(..)``, ``cb *= dt_k``, mask, cast to x's dtype);
    float64 sums; the result in x's dtype."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)                                   # (b, c, l, h, p)
    Cc = _chunked(C[:, :, 0], nchunks, chunk)                          # (b, c, l, n)
    dA = dA_cumsum.float()                                             # (b, h, c, l)
    y_off = torch.einsum("bcln,bchpn,bhcl->bclhp", Cc, states.double(), _exp_f32(dA).double())
    seg = torch.clamp_max(dA[..., :, None] - dA[..., None, :], 0.0)    # (b, h, c, m, k) fp32: min(dA_m - dA_k, 0)
    Pm = cb[:, :, 0].float()[:, :, None] * _exp_f32(seg).permute(0, 2, 1, 3, 4)      # (b, c, h, m, k) fp32
    Pm = Pm * dt.float().permute(0, 2, 1, 3)[:, :, :, None, :]                        # * dt_k
    Pm = torch.where(_tril(chunk, x.device), Pm, torch.zeros_like(Pm)).to(x.dtype).double()
    y = y_off + torch.einsum("bchls,bcshp->bclhp", Pm, xc) + D.double()[None, None, None, :, None] * xc
    return y.reshape(batch, nchunks * chunk, nheads, headdim)[:, :seqlen].to(x.dtype)


def chunk_scan_dx_ref(x, dt, dA_cumsum, B, CB, dout, dstates, D, dx):
    """Reference of the chunk-scan input backward
    (:func:`neuronspark.ops.gluon.dendritic_chunk_scan_dx.chunk_scan_dx_gluon`, with the FTZ decay): acc[m] =
    exp(min(dA_last - dA_m, 0)) B_m dstates^T + sum_{k >= m} K[k, m] dout_k with the dot operand K = bf16(where(k >= m,
    CB[k, m] ex2ftz(min(dA_k - dA_m, 0) log2 e), 0)) formed in fp32 as the kernel forms it (cast to dout's dtype); dx =
    acc dt_m + D dout_m; ddt[m] = sum_p acc x_m; dD = sum dout x; float64 sums.  Returns (dx in x's dtype, ddt (b, h, c,
    l) fp32, dD (h,) fp32); ``dx`` (the output buffer argument of the kernel launcher) is ignored."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)
    do = _chunked(dout, nchunks, chunk)
    Bc = _chunked(B[:, :, 0], nchunks, chunk)
    dA = dA_cumsum.float()
    sc = _exp_f32(torch.clamp_max(dA[..., -1:] - dA, 0.0)).double()   # (b, h, c, l)
    acc = torch.einsum("bcln,bchpn,bhcl->bclhp", Bc, dstates.double(), sc)
    seg = torch.clamp_max(dA[..., :, None] - dA[..., None, :], 0.0)    # (b, h, c, k, m) fp32: min(dA_k - dA_m, 0)
    K = CB[:, :, 0].float()[:, :, None] * _ex2ftz_ref(seg).permute(0, 2, 1, 3, 4)    # (b, c, h, k, m) fp32
    K = torch.where(_tril(chunk, x.device), K, torch.zeros_like(K)).to(dout.dtype).double()
    acc = acc + torch.einsum("bchkm,bckhp->bcmhp", K, do)
    dtc = dt.double().permute(0, 2, 3, 1)                              # (b, c, l, h)
    dxr = acc * dtc[..., None] + do * D.double()[None, None, None, :, None]
    ddt = (acc * xc).sum(-1).permute(0, 3, 1, 2)                       # (b, h, c, l)
    dD = (do * xc).sum((0, 1, 2, 4))
    dxr = dxr.reshape(batch, nchunks * chunk, nheads, headdim)[:, :seqlen]
    return dxr.to(x.dtype), ddt.float(), dD.float()


def dda_ref(x, dt, dA_cumsum, dout, cb):
    """float64 reference of ``gluon.dendritic_dda.dda_gluon`` + ``dda_asm``: g_h[m, n] = (dout_h[m] . x_h[n]) dt_n
    exp(min(dA_m - dA_n, 0)); dCB[m, n] = sum_h g_h[m, n] for n <= m (0 above); ddA_intra[k] = sum_{m >= k} sum_{n <
    k} g_h[m, n] CB[m, n] (n < m).
    Returns (dCB (b, c, 1, chunk, chunk) fp32, ddA_intra (b, h, c, chunk) fp32)."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk = dt.shape
    xc = _chunked(x, nchunks, chunk)
    do = _chunked(dout, nchunks, chunk)
    dA = dA_cumsum.double()
    tril = _tril(chunk, x.device)
    g = torch.einsum("bcmhp,bcnhp->bhcmn", do, xc)
    g = g * dt.double()[..., None, :] * torch.exp(torch.clamp_max(dA[..., :, None] - dA[..., None, :], 0.0))
    dcb = (g * tril).sum(1)[:, :, None]                                # (b, c, 1, m, n)
    strict = tril & ~torch.eye(chunk, dtype=torch.bool, device=x.device)
    G = g * cb[:, :, 0].double()[:, None] * strict                     # (b, h, c, m, n)
    Q = torch.cumsum(G, dim=-1) - G                                    # Q[m, k] = sum_{n < k} G[m, n]
    dda = (Q * tril).sum(-2)                                           # sum over m >= k
    return dcb.float(), dda.float()


def softplus_ref(v: torch.Tensor) -> torch.Tensor:
    """The write-strength softplus of the kernels: ``where(v <= 20, log(exp(v) + 1), v)``; the exponential is taken of
    ``min(v, 20)`` so that the unselected branch stays finite under autograd (the selected values are unchanged)."""
    return torch.where(v <= 20.0, torch.log(torch.exp(torch.clamp_max(v, 20.0)) + 1.0), v)


def ssd_forward_ref(x, dt_raw, A, B, C, chunk_size, D, dt_bias):
    """Pure-torch float32 chunked-scan forward of the dendritic-layer call (differentiable): dt = softplus(dt_raw +
    dt_bias) (kernel form), dA
    = dt A per step, chunked: intra-chunk y_diag[l] = sum_{s <= l} (C_l . B_s) exp(dA_cs[l] - dA_cs[s]) dt_s x_s, chunk
    states and their passing, the inter-chunk term exp(dA_cs[l]) C_l s_c^T, and D x. x (b, l, h, P), dt_raw (b, l, h), A
    / D / dt_bias (h,),
    B / C (b, l, 1, N); returns y (b, l, h, P) in x's dtype.

    The forward is IEEE float32 under any caller setting: it runs with autocast off (under bf16 autocast PyTorch casts
    the operands of a CUDA ``einsum`` to bf16) and with ``torch.backends.cuda.matmul.allow_tf32`` off (the caller's
    setting is put back before returning, also when the forward raises); one rounding to x's dtype at the end.  The
    backward is autograd's and runs under the settings of the caller's ``backward()``."""
    with _ieee_float32(x.device):
        return _ssd_forward_f32(x, dt_raw, A, B, C, chunk_size, D, dt_bias)


@contextlib.contextmanager
def _ieee_float32(device: torch.device) -> Iterator[None]:
    """Autocast off and IEEE float32 products (no TF32) inside; the caller's settings on exit.  The cuBLAS switch is
    read and restored through ``allow_tf32``; a float32 matmul precision the caller chose by name (``"medium"`` /
    ``"high"``: ``torch.set_float32_matmul_precision``) is set again by name, which ``allow_tf32 = True`` alone
    would turn into ``"high"``."""
    mm = torch.backends.cuda.matmul
    saved_tf32 = mm.allow_tf32
    try:
        saved_name = torch.get_float32_matmul_precision()
    except RuntimeError:                 # set through both interfaces: the name is not readable, the switch is
        saved_name = None
    mm.allow_tf32 = False
    try:
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        mm.allow_tf32 = saved_tf32
        if saved_name is not None:
            torch.set_float32_matmul_precision(saved_name)


def _ssd_forward_f32(x, dt_raw, A, B, C, chunk_size, D, dt_bias):
    """:func:`ssd_forward_ref`'s expressions (float32 operands; the process settings are the caller's)."""
    batch, seqlen, nheads, headdim = x.shape
    nchunks = math.ceil(seqlen / chunk_size)
    L = nchunks * chunk_size

    def pad(t):
        if int(t.shape[1]) == L:
            return t
        return F.pad(t, [0, 0] * (t.dim() - 2) + [0, L - int(t.shape[1])])

    dt = softplus_ref(dt_raw.float() + dt_bias.float())                # (b, l, h)
    dt = pad(dt).reshape(batch, nchunks, chunk_size, nheads)           # padded steps: dt 0
    xc = pad(x.float()).reshape(batch, nchunks, chunk_size, nheads, headdim)
    Bc = pad(B[:, :, 0].float()).reshape(batch, nchunks, chunk_size, -1)
    Cc = pad(C[:, :, 0].float()).reshape(batch, nchunks, chunk_size, -1)
    dA = dt * A.float()                                                # (b, c, l, h)
    dA_cs = torch.cumsum(dA, dim=2).permute(0, 3, 1, 2)                # (b, h, c, l)
    CB = torch.einsum("bcln,bcsn->bcls", Cc, Bc)
    tril = _tril(chunk_size, x.device)
    decay = torch.exp(torch.clamp_max(dA_cs[..., :, None] - dA_cs[..., None, :], 0.0)) * tril     # (b, h, c, l, s)
    M = CB[:, :, None] * decay.permute(0, 2, 1, 3, 4) * dt.permute(0, 1, 3, 2)[:, :, :, None, :]  # (b, c, h, l, s)
    y = torch.einsum("bchls,bcshp->bclhp", M, xc)
    w = torch.exp(torch.clamp_max(dA_cs[..., -1:] - dA_cs, 0.0)) * dt.permute(0, 3, 1, 2)       # (b, h, c, s)
    S = torch.einsum("bhcs,bcshp,bcsn->bchpn", w, xc, Bc)
    s = torch.zeros_like(S[:, 0])
    prev = []
    for c in range(nchunks):
        prev.append(s)
        s = torch.exp(dA_cs[:, :, c, -1])[..., None, None] * s + S[:, c]
    prev = torch.stack(prev, dim=1)                                    # (b, c, h, p, n)
    y = y + torch.einsum("bcln,bchpn,bhcl->bclhp", Cc, prev, torch.exp(dA_cs))
    y = y + D.float()[None, None, None, :, None] * xc
    return y.reshape(batch, L, nheads, headdim)[:, :seqlen].to(x.dtype)
