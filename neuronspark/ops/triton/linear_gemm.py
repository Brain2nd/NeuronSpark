"""The bf16 products of ``linear`` on the GB10 (compute capability 12.1), one kernel on the tensor cores: the product
``y = x @ w^T`` with ``x`` (..., K) bf16 and ``w`` (N, K) bf16 (:func:`linear_gemm`: the inference product of several
rows and the training forward) and its input gradient ``dx = dy @ w`` with ``dy`` (..., N) bf16
(:func:`linear_gemm_dx`: the training backward; bf16 for a bf16 input, the fp32 sums for an fp32 input).

cuBLAS's bf16 GEMM serves many shapes on that GPU with a split-K kernel whose partial sums are bf16 (several roundings
per output: at (N, K) = (2048, 12288), (512, 2048) or (256, 2048) a quarter to a third of the outputs of a 2,048-row
product are not the correctly rounded product; at 512 rows and (128, 1536) or (256, 1536) a fifth to a third, and
outputs that leave the per-operator rule against the float64 product), and which of its kernels serves a product
depends on the number of rows: the bits of a row change with the rows that share its call (a prefill in two calls
against one prefill).  Here every output is the same chain: the tensor core's sums of 16 products (``mma.sync``
m16n8k16: bf16 operands, fp32 accumulation) added to one fp32 accumulator in the order of the contraction index,
rounded to bf16 once.  A row's result does not depend on the number of rows of the call, on its place among them or
on the tile configuration.  The reference is :func:`neuronspark.ops.linear.linear_ref` (the bf16 operands multiplied
in float64, one bf16 rounding; its input gradient the float64 product ``dy @ w`` rounded once).

A program computes ``BM`` rows by ``BN`` output features: per tile of ``BK`` contraction indices the two operand
tiles are loaded (pipelined ``num_stages`` deep) and multiplied into the accumulator in registers.  Rows are addressed
as (batch entry, row) with two strides, so a (B, T, K) view of rows stored in another order is multiplied where it
lies; the programs of ``GM`` consecutive row tiles run next to each other for every feature tile (they share its
weight tile).  The input gradient reads the same (N, K) weight where it lies, its rows as the contraction index (a
weight tile is ``BK`` rows by ``BN`` consecutive columns): no transposed copy is made; a contraction over more than
``GEMM_DX_BLOCK`` weight rows (the readout's) is one launch a block of rows, the fp32 sums of the blocks added in
their order (each by an fp32 addition, a last block of one row included).  The tile configuration is chosen by
:func:`gemm_tile` from the shape of the call; ``GEMM_LARGE_GROUPS`` holds the row-group size and pipeline depth of
the launch models' largest prefill products (a configuration changes the time of a product, not its bits).

:func:`neuronspark.ops.linear.linear` routes its products with a bf16 result here on that GPU: the inference products
of several rows (one row and the few-feature products of 2 to 32 rows keep their kernels,
:mod:`neuronspark.ops.triton.linear_row` and :mod:`neuronspark.ops.triton.linear_small_n`), the training forward
and the input gradient (of an fp32 input too: its fp32 sums are the kernel's accumulator, stored unrounded).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from neuronspark.ops.triton import require_cuda

__all__ = ["GEMM_LARGE", "GEMM_MID", "GEMM_SHORT", "GEMM_NARROW", "GEMM_FEW", "GEMM_FEW_32", "GEMM_FEW_STREAM",
           "GEMM_FEW_STREAM_32", "GEMM_FEW_ROWS", "GEMM_STREAM_MIN", "GEMM_NARROW_N", "GEMM_SHORT_ROWS", "GEMM_MID_MIN",
           "GEMM_LARGE_MIN", "GEMM_LARGE_GROUPS", "GEMM_DX_BLOCK", "GEMM_DX_BLOCK_GM", "gemm_tile", "linear_gemm",
           "linear_gemm_dx"]

# ================================================================================================ fixed constants
#: tile configurations (BM, BN, BK, GM, warps, stages), selected by gemm_tile.  Measured on the GB10 in a replayed
#: graph against cuBLAS's bf16 product of the same operands: 65 - 90 % of its time on the prefill's products (4,096
#: rows by (2048, 12288), (25024, 2048), (6144, 2048), (2048, 2048)); on the decode step's products, one product per
#: weight over the distinct weights of a step (every weight read from the memory): 63 - 94 % at one row beyond
#: ROW_MAX_N output features, 92 - 97 % at 8 rows and 81 - 93 % at 32 rows on weights of at least GEMM_STREAM_MIN
#: elements, 98 and 102 % at 8 and 32 rows on (2048, 2048); and 1.2 - 1.6 times its time on products of a few
#: microseconds (32 rows by 16 to 64 features: 0.006 against 0.004 ms)
GEMM_LARGE = (128, 128, 32, 8, 4, 4)        # at least GEMM_LARGE_MIN tiles of 128 x 128
GEMM_MID = (128, 64, 32, 8, 4, 4)           # fewer
GEMM_SHORT = (64, 64, 64, 8, 4, 3)          # runs of at most GEMM_SHORT_ROWS rows, or fewer than GEMM_MID_MIN tiles
GEMM_NARROW = (64, 16, 64, 8, 4, 3)         # at most GEMM_NARROW_N output features
GEMM_FEW = (16, 64, 64, 8, 4, 3)            # runs of at most 16 rows (a decode step)
GEMM_FEW_32 = (32, 64, 64, 8, 2, 3)         # runs of 17 to GEMM_FEW_ROWS rows
# runs of at most GEMM_FEW_ROWS rows on a weight of at least GEMM_STREAM_MIN elements: the product is bound by reading
# the weight once from the memory (a decode step reads every weight of the model between two uses of one)
GEMM_FEW_STREAM = (16, 16, 512, 8, 1, 3)    # at most 16 rows: programs of one warp on 16 output features, a K tile
#                                             of 512, three tiles in flight
GEMM_FEW_STREAM_32 = (16, 32, 1024, 8, 2, 2)  # 17 to GEMM_FEW_ROWS rows (two row tiles read every weight tile)
GEMM_FEW_ROWS = 32
GEMM_STREAM_MIN = 1 << 23
GEMM_NARROW_N = 32
GEMM_SHORT_ROWS = 256
GEMM_MID_MIN = 32                           # tiles of 128 x 64
GEMM_LARGE_MIN = 96                         # tiles of 128 x 128
#: products of the launch models' prefill that take less time with another row-group size or pipeline depth than
#: GEMM_LARGE's (each product alone, medians of three sweeps): (N, K) -> ((least number of rows, GM, stages), ...), the
#: first entry whose number of rows the call reaches; every other shape and fewer rows keep GEMM_LARGE's
GEMM_LARGE_GROUPS = {
    (2048, 12288): ((6144, 2, 3), (2048, 6, 4)),
    (1024, 6144): ((2048, 2, 4),),
    (6448, 512): ((1024, 3, 4),),
}

#: the input gradient of a contraction over more weight rows than this (the readout's: the vocabulary) runs in blocks
#: of this many rows, one launch a block with row groups of GEMM_DX_BLOCK_GM, the fp32 sums of a block added to
#: those of the blocks before it.  The programs of a launch start together and read the operand tiles they share at
#: the same time; over one pass of 151,680 rows they drift apart and each reads its tiles from the memory.  8,192
#: rows by (151680, K), fp32 result, ms in one pass | in blocks | cuBLAS: K 2048: 196.8 | 72.0 | 182.4; 1536: 49.7 |
#: 50.0 | 242.3; 1024: 89.3 | 34.3 | 65.2; 512: 23.1 | 18.1 | 47.9.  (25024, 2048) is not faster in blocks
GEMM_DX_BLOCK = 32768
GEMM_DX_BLOCK_GM = 4


def gemm_tile(rows: int, runs: int, n: int, k: int, groups: bool = True) -> Tuple[int, int, int, int, int, int]:
    """(BM, BN, BK, GM, warps, stages) of the kernel for ``runs`` runs of ``rows`` rows, ``n`` output features and a
    contraction over ``k`` indices.  The K tile is halved until it divides ``k`` (16 at least: a last tile past ``k``
    is read under a mask).  ``groups``: whether ``GEMM_LARGE_GROUPS`` is consulted (the table holds forward products:
    the input gradient passes False)."""
    rows, runs, n, k = int(rows), int(runs), int(n), int(k)
    if rows <= GEMM_FEW_ROWS:
        if n * k >= GEMM_STREAM_MIN:
            tile = GEMM_FEW_STREAM if rows <= 16 else GEMM_FEW_STREAM_32
        else:
            tile = GEMM_FEW if rows <= 16 else GEMM_FEW_32
    elif n <= GEMM_NARROW_N:
        tile = GEMM_NARROW
    elif rows <= GEMM_SHORT_ROWS or triton.cdiv(rows, 128) * runs * triton.cdiv(n, 64) < GEMM_MID_MIN:
        tile = GEMM_SHORT
    elif triton.cdiv(rows, 128) * runs * triton.cdiv(n, 128) >= GEMM_LARGE_MIN:
        tile = GEMM_LARGE
        for least, gm, stages in (GEMM_LARGE_GROUPS.get((n, k), ()) if groups else ()):
            if rows * runs >= least:
                tile = (tile[0], tile[1], tile[2], gm, tile[4], stages)
                break
    else:
        tile = GEMM_MID
    bm, bn, bk, gm, nw, st = tile
    while bk > 16 and k % bk:
        bk //= 2
    return bm, bn, bk, gm, nw, st


# ================================================================================================ kernel
@triton.jit
def _gemm_kernel(X, W, Y, NB, T, N, K, s_xb, s_xt,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, KTAIL: tl.constexpr,
                 WT: tl.constexpr, NTAIL: tl.constexpr, F32: tl.constexpr, ACC: tl.constexpr):
    # program: BM rows of one run by BN output features; row tiles in groups of GM, the feature tiles of a group
    # one after the other.  N output features, K contraction indices; the weight is (N, K) row-major, or with WT
    # (K, N) row-major (the input gradient: the contraction runs over the weight's rows).  The result is bf16, the
    # fp32 sum rounded once, or with F32 the fp32 sum itself
    pid = tl.program_id(0)
    nt = tl.cdiv(T, BM)
    nm = NB * nt
    nn = tl.cdiv(N, BN)
    per = GM * nn
    first = (pid // per) * GM
    gsz = tl.minimum(nm - first, GM)
    rt = first + (pid % per) % gsz
    pn = (pid % per) // gsz
    b = (rt // nt).to(tl.int64)
    rows = (rt % nt) * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    # rows and features past the end read the last one: their sums are stored nowhere.  With WT the features are the
    # direction the weight is contiguous in, and an index under a minimum is not contiguous to the compiler (the tile
    # would be read one element at a time): the features past the end are read under a mask there (NTAIL)
    xp = X + b * s_xb + tl.minimum(rows, T - 1).to(tl.int64)[:, None] * s_xt + kk[None, :]
    if WT:
        wp = W + kk.to(tl.int64)[:, None] * N + cols[None, :]
    else:
        wp = W + tl.minimum(cols, N - 1).to(tl.int64)[:, None] * K + kk[None, :]
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        if WT:
            if KTAIL:
                live = (k0 + kk) < K
                a = tl.load(xp + k0, mask=live[None, :], other=0.0)
                if NTAIL:
                    w = tl.load(wp + k0.to(tl.int64) * N, mask=live[:, None] & (cols < N)[None, :], other=0.0)
                else:
                    w = tl.load(wp + k0.to(tl.int64) * N, mask=live[:, None], other=0.0)
            else:
                a = tl.load(xp + k0)
                if NTAIL:
                    w = tl.load(wp + k0.to(tl.int64) * N, mask=(cols < N)[None, :], other=0.0)
                else:
                    w = tl.load(wp + k0.to(tl.int64) * N)
            acc = tl.dot(a, w, acc)
        else:
            if KTAIL:
                live = (k0 + kk) < K
                a = tl.load(xp + k0, mask=live[None, :], other=0.0)
                w = tl.load(wp + k0, mask=live[None, :], other=0.0)
            else:
                a = tl.load(xp + k0)
                w = tl.load(wp + k0)
            acc = tl.dot(a, w.T, acc)
    yp = Y + (b * T + rows.to(tl.int64))[:, None] * N + cols[None, :]
    ym = (rows < T)[:, None] & (cols < N)[None, :]
    if F32:
        if ACC:
            acc = tl.load(yp, mask=ym, other=0.0) + acc
        tl.store(yp, acc, mask=ym)
    else:
        tl.store(yp, acc.to(tl.bfloat16), mask=ym)


# ================================================================================================ launcher
def _runs(x: torch.Tensor) -> torch.Tensor:
    """``x`` (..., K) as runs of rows (NB, T, K) with a unit last stride: a view when the layout allows one (rows at
    one stride; else the leading dimensions as runs), a copy otherwise."""
    k = int(x.shape[-1])
    if k > 1 and x.stride(-1) != 1:
        x = x.contiguous()
    try:
        return x.view(1, -1, k)
    except RuntimeError:
        pass
    if x.dim() >= 3:
        try:
            return x.view(-1, int(x.shape[-2]), k)
        except RuntimeError:
            pass
    return x.contiguous().view(1, -1, k)


def _launch(x3: torch.Tensor, w: torch.Tensor, tile: Tuple[int, int, int, int, int, int],
            transposed: bool = False, lead: Optional[Tuple[int, ...]] = None, f32: bool = False,
            into: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The kernel on runs of rows ``x3`` (NB, T, K) and the contiguous weight: (N, K), or with ``transposed`` (K, N)
    read where it lies (the contraction over its rows).  The result is allocated as (*lead, N), (NB, T, N) when
    ``lead`` is None: a tensor of its own, not a view (an autograd Function returns it as its output); bf16, or with
    ``f32`` the fp32 sums.  With ``into`` (fp32, the result's shape) the sums are added to its values by one fp32
    addition an element and it is returned; a contraction of one index is refused there."""
    nb, t, k = (int(s) for s in x3.shape)
    n = int(w.shape[1] if transposed else w.shape[0])
    bm, bn, bk, gm, nw, st = tile
    if into is not None and k == 1:
        # the kernel is specialized on a contraction of one index and has no loop over it then; the compiler merges
        # the product with the addition to the stored sums into one tensor-core operation, whose addition truncates
        raise RuntimeError("neuronspark.linear_gemm: sums of a contraction of one index are not added in the kernel")
    if into is None:
        y = torch.empty(((nb, t) if lead is None else tuple(lead)) + (n,),
                        dtype=torch.float32 if f32 else torch.bfloat16, device=x3.device)
    else:
        y = into                                   # fp32 sums of another part of the contraction: added to
    grid = (nb * triton.cdiv(t, bm) * triton.cdiv(n, bn),)
    with torch.cuda.device(x3.device.index):
        _gemm_kernel[grid](x3, w, y, nb, t, n, k, int(x3.stride(0)), int(x3.stride(1)),
                           BM=bm, BN=bn, BK=bk, GM=gm, KTAIL=bool(k % bk), WT=bool(transposed),
                           NTAIL=bool(transposed) and bool(n % bn), F32=bool(f32), ACC=into is not None,
                           num_warps=nw, num_stages=st)
    return y


def linear_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """(..., N) bf16 = x @ w^T: ``x`` (..., K) bf16 and ``w`` (N, K) bf16 of any strides (a weight that is not
    contiguous is copied), on one CUDA device.  The result is a new contiguous tensor (not a view)."""
    require_cuda(x, "linear_gemm")
    if (x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or w.dim() != 2 or x.dim() < 1 or w.device != x.device
            or int(x.shape[-1]) != int(w.shape[1])):
        raise RuntimeError(f"neuronspark.linear_gemm: x {x.dtype} {tuple(x.shape)} on {x.device} and w {w.dtype} "
                           f"{tuple(w.shape)} on {w.device}: bf16 (..., K) and bf16 (N, K) on one device expected")
    w = w.contiguous()
    n, k = (int(s) for s in w.shape)
    lead = tuple(int(s) for s in x.shape[:-1])
    if x.numel() == 0 or n == 0:
        return torch.zeros((*lead, n), dtype=torch.bfloat16, device=x.device)
    x3 = _runs(x)
    return _launch(x3, w, gemm_tile(int(x3.shape[1]), int(x3.shape[0]), n, k), lead=lead)


def linear_gemm_dx(dy: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """(..., K) = dy @ w, the input gradient of ``y = x @ w^T``: ``dy`` (..., N) bf16 of any strides and ``w``
    (N, K) bf16 (a weight that is not contiguous is copied), on one CUDA device.  The weight is read where it lies,
    its rows the contraction index; every output is the fp32 sum over the rows of ``w`` in their order: rounded to
    bf16 once (``out_dtype`` bf16: for N up to ``GEMM_DX_BLOCK`` the bits of
    ``linear_gemm(dy, w.t().contiguous())``), or stored as it is (``out_dtype`` fp32: the input gradient of an fp32
    input).  A contraction over more than ``GEMM_DX_BLOCK`` rows is summed in blocks of that many rows: the fp32 sum
    of each block in the order of its rows, the blocks' sums added in their order (a function of N alone: a row's
    result does not depend on its call).  The result is a new contiguous tensor (not a view)."""
    require_cuda(dy, "linear_gemm_dx")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError(f"neuronspark.linear_gemm_dx: out_dtype {out_dtype}: bf16 or fp32 expected")
    if (dy.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or w.dim() != 2 or dy.dim() < 1
            or w.device != dy.device or int(dy.shape[-1]) != int(w.shape[0])):
        raise RuntimeError(f"neuronspark.linear_gemm_dx: dy {dy.dtype} {tuple(dy.shape)} on {dy.device} and w "
                           f"{w.dtype} {tuple(w.shape)} on {w.device}: bf16 (..., N) and bf16 (N, K) on one device "
                           "expected")
    w = w.contiguous()
    n, k = (int(s) for s in w.shape)
    lead = tuple(int(s) for s in dy.shape[:-1])
    if dy.numel() == 0 or k == 0:
        return torch.zeros((*lead, k), dtype=out_dtype, device=dy.device)
    d3 = _runs(dy)
    runs, rows = int(d3.shape[0]), int(d3.shape[1])
    if n <= GEMM_DX_BLOCK:
        return _launch(d3, w, gemm_tile(rows, runs, k, n, groups=False), transposed=True, lead=lead,
                       f32=out_dtype == torch.float32)
    out = None
    for n0 in range(0, n, GEMM_DX_BLOCK):
        n1 = min(n, n0 + GEMM_DX_BLOCK)
        tile = gemm_tile(rows, runs, k, n1 - n0, groups=False)
        if tile[0] == GEMM_LARGE[0]:
            tile = (tile[0], tile[1], tile[2], GEMM_DX_BLOCK_GM, tile[4], tile[5])
        if n1 - n0 == 1:
            # a last block of one weight row: its products are added by an fp32 addition of their own (see _launch)
            out += _launch(d3[:, :, n0:n1], w[n0:n1], tile, transposed=True, lead=lead, f32=True)
        else:
            out = _launch(d3[:, :, n0:n1], w[n0:n1], tile, transposed=True, lead=lead, f32=True, into=out)
    return out if out_dtype == torch.float32 else out.to(torch.bfloat16)
