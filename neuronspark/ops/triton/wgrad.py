"""Weight gradient of the linear operator for the products that leave cuBLAS's GEMM short of the GPU: ``dW (n, K) fp32 =
dy[:, :n]^T x`` over all rows as S partial products of row chunks, and on the GB10 the large products in the
package's kernel.

cuBLAS runs the weight-gradient GEMM of a projection with few output tiles (the gates, low-rank factors and head
projections of every layer) as a few long programs over all rows: 12 us for a (512, 512) weight over 8,192 rows on a
B200, where its operands take 2 us to read.  Here the rows are cut into S chunks of equal length and cuBLAS's batched
GEMM computes the S partial products at once (``torch.bmm`` with an fp32 output: S times the programs, each over a
chunk); one kernel then adds the S partials in the order s = 0, 1, ..., S - 1 and writes the sum (``out = sum``) or
adds it into the buffer (``out = out + sum``), and the buffer's version counter is advanced as an ``out=`` operation
advances it.  The partial sum's order is fixed and the batched GEMM's for a shape on one stream: the same bits at every
call on one stream (one GPU, one cuBLAS version).  The sums are fp32 as in the single GEMM: values that cancel across
rows lose what an fp32 addition loses in any order.

:func:`chunks` gives S from (n, K, rows): the chunk length 1,024 rows when the product is narrow (min(n, K) at most
``WG_NARROW`` or at most 4 tiles of 128 x 128) and 2,048 rows otherwise, S the power of two of rows / chunk, at most
``WG_MAX_CHUNKS``, halved while S x tiles exceeds ``WG_MAX_PROGRAMS``; products of more than ``WG_TILES_PER_KROW`` tiles
per 1,024 rows, and those S < 2 leaves, stay one cuBLAS GEMM (the rule measured on the weight-gradient shapes of the
four README scales at 1,024 to 8,192 rows).

On the GB10 the products that stay one GEMM, of at least ``WG_GEMM_MIN_TILES`` tiles of 128 x 128 over at least
``WG_GEMM_MIN_ROWS`` rows (:func:`takes_product`: at the 2B scale the in- and out-projections, the readout and the
projections of 512 to 6,144 by 2,048 features), run in ``_wgrad_kernel`` instead of cuBLAS's GEMM, which computes them
at 61 to 63 TFLOP/s there (4,096 rows: 6.7 ms written and 6.9 ms added into the buffer for a (25024, 2048) weight, 3.4
and 3.6 ms for (2048, 12288), 40.7 and 41.9 ms for (151669, 2048); the kernel 4.6 and 5.4, 2.3 and 2.7, 28.1 and
31.8 ms: 90 to 92 TFLOP/s written, 77 to 80 added).  From 48 tiles on the kernel is the faster one at the row counts
measured, 1,024 to 16,384 (level in two cells: 64 tiles at 1,024 rows, a (6448, 512) weight at 4,096); products of
32 tiles are level with cuBLAS's and smaller ones slower (one program runs at the rate of an SM's share of the GPU,
and they have fewer programs than the GPU has SMs).  A program computes a tile of gradient elements: per 32 rows it
reads the two operand tiles where they lie and multiplies them on the tensor cores into fp32 accumulators in
registers, the rows in their order, then writes the sums or adds them to the buffer's values (one fp32 addition an
element, as the reference's).  The programs of the operand with fewer feature tiles are launched next to each other,
so that the tile they share of the other operand is read from memory once (the other order runs at 27 TFLOP/s).

:func:`product_tile` gives the program's tile: 128 x 128 elements with 4 warps (two programs an SM); a product of at
least ``WG_GEMM_WIDE_MIN_TILES`` tiles takes 128 x 256 elements with 8 warps (one program an SM) once its narrower
operand is more than ``WG_GEMM_WIDE_BYTES`` over the rows (2 min(n, K) rows bytes: above 4,096 rows at 2,048
features, above 16,384 at 512), and a product of ``WG_GEMM_LONG_TILES`` tiles or more (the readout's weight) from
that size on.  Below that the smaller program is the faster one (by up to 15 % at 1,024 and 2,048 rows of the 2B
scale's products); past it the smaller program's rate falls and changes from run to run (the (25024, 2048) weight
written at 8,192 rows: 12.3 ms, the wider program 9.1 ms; at 16,384 rows 24.9 and 17.8 ms; an (18832, 1536) weight at
16,384 rows 20.8 and 10.3 ms), while the wider one holds 85 to 94 TFLOP/s.  At exactly that size the 2B scale's
training step of one row of 4,096 tokens is 6 ms (0.3 %) faster with the smaller program for every product but the
readout's, which is level there; the readout's weight is 4 % faster in the wider program at the 500M scale's 8,192
rows and 10 % at the 200M scale's 16,384.  A product of fewer tiles keeps the smaller program at every row count
(the wider ones take up to 41 % more time there).  Both sum 32 rows a step in the rows' order: the same bits.  The
same bits at every call, in a new tensor, a given one and a zeroed buffer.

:func:`neuronspark.ops.linear.linear`'s backward computes every weight gradient through :func:`weight_grad` on CUDA.
Reference :func:`weight_grad_ref`: the bf16 operands multiplied in float64, the fp32 result (added into ``out`` in
fp32).  The sums run in another order than cuBLAS's single GEMM.
"""
from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from neuronspark.ops.triton import is_gb10, require_cuda

__all__ = ["WG_NARROW", "WG_MAX_CHUNKS", "WG_MAX_PROGRAMS", "WG_TILES_PER_KROW", "SUM_BLOCK", "SUM_WARPS",
           "WG_GEMM_TILE", "WG_GEMM_WIDE_TILE", "WG_GEMM_WIDE_BYTES", "WG_GEMM_WIDE_MIN_TILES", "WG_GEMM_LONG_TILES",
           "WG_GEMM_MIN_TILES", "WG_GEMM_MIN_ROWS", "chunks", "takes_product", "product_tile", "weight_grad", "weight_grad_ref"]

# ================================================================================================ fixed constants
#: a product with min(n, K) at most this many features (or at most 4 tiles) takes chunks of 1,024 rows, else 2,048
WG_NARROW = 32
#: chunks at most; S x tiles (of 128 x 128) at most
WG_MAX_CHUNKS = 8
WG_MAX_PROGRAMS = 128
#: a product of more tiles than this per 1,024 rows stays one GEMM
WG_TILES_PER_KROW = 6
#: the partial sum: elements per program, warps
SUM_BLOCK = 1024
SUM_WARPS = 4
#: the product kernel (the GB10): a program's tile (BM, BN, BR, warps, stages), and the wide one a product of at least
#: WG_GEMM_WIDE_MIN_TILES tiles of 128 x 128 takes once its narrower operand is more than WG_GEMM_WIDE_BYTES over the
#: rows, a product of WG_GEMM_LONG_TILES tiles or more from that size on
WG_GEMM_TILE = (128, 128, 32, 4, 4)
WG_GEMM_WIDE_TILE = (128, 256, 32, 8, 4)
WG_GEMM_WIDE_BYTES = 1 << 24
WG_GEMM_WIDE_MIN_TILES = 256
WG_GEMM_LONG_TILES = 4096
#: the tiles of 128 x 128 and the rows a product has at least for the kernel
WG_GEMM_MIN_TILES = 48
WG_GEMM_MIN_ROWS = 1024


# ================================================================================================ kernel
@triton.jit
def _sum_partials_kernel(PS, OUT, NK, S: tl.constexpr, ACC: tl.constexpr, BLOCK: tl.constexpr):
    """out[i] = (out[i] +) ps[0, i] + ps[1, i] + ... + ps[S - 1, i], in this order."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < NK
    acc = tl.load(PS + i, mask=m, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(PS + s * NK + i, mask=m, other=0.0)
    if ACC:
        acc = tl.load(OUT + i, mask=m, other=0.0) + acc
    tl.store(OUT + i, acc, mask=m)


@triton.jit
def _dy_tile(ap, s_dy, feats, P, r0, rr, R, RTAIL: tl.constexpr, MTAIL: tl.constexpr):
    """dy's tile of the BR rows from r0 on, addressed (features, rows): features past P and rows past R are zeros."""
    p = ap + r0.to(tl.int64) * s_dy
    if RTAIL:
        live = (r0 + rr) < R
        if MTAIL:
            a = tl.load(p, mask=(feats < P)[:, None] & live[None, :], other=0.0)
        else:
            a = tl.load(p, mask=live[None, :], other=0.0)
    else:
        if MTAIL:
            a = tl.load(p, mask=(feats < P)[:, None], other=0.0)
        else:
            a = tl.load(p)
    return a


@triton.jit
def _x_tile(bp, s_x, cols, K, r0, rr, R, RTAIL: tl.constexpr, NTAIL: tl.constexpr):
    """x's tile of the BR rows from r0 on, addressed (rows, features): features past K and rows past R are zeros."""
    p = bp + r0.to(tl.int64) * s_x
    if RTAIL:
        live = (r0 + rr) < R
        if NTAIL:
            b = tl.load(p, mask=live[:, None] & (cols < K)[None, :], other=0.0)
        else:
            b = tl.load(p, mask=live[:, None], other=0.0)
    else:
        if NTAIL:
            b = tl.load(p, mask=(cols < K)[None, :], other=0.0)
        else:
            b = tl.load(p)
    return b


@triton.jit(do_not_specialize=["R"])
def _wgrad_kernel(DY, X, OUT, R, P, N, K, s_dy, s_x,
                  BM: tl.constexpr, HM: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr, NFAST: tl.constexpr,
                  RTAIL: tl.constexpr, MTAIL: tl.constexpr, NTAIL: tl.constexpr, ACC: tl.constexpr):
    """out[n, k] = (out[n, k] +) the fp32 sum over the rows r, in their order, of dy[r, n] x[r, k].

    A program computes BM features of dy (rows of the result) by BN features of x (its columns) on the tensor cores:
    per tile of BR rows the two operand tiles are read where they lie (each BR rows by its features, the features
    the direction it is contiguous in) and multiplied into the accumulator in registers.  The programs of one
    operand's feature tiles run next to each other (NFAST: dy's, else x's): they share the other operand's tile.

    dy's tile is addressed as (features, rows) and x's as (rows, features): the product is ``tl.dot(a, b)`` with no
    transposition between the load and the product, and the compiler then copies both tiles asynchronously into
    the shared memory, row tiles ahead of their use.  A tile addressed as (rows, features) and transposed for the
    product is read through registers instead (Triton 3.5.1), stored to the shared memory in the iteration that
    multiplies it: a fifth to a quarter more time on the GB10 for the same bits.

    Added into the buffer (ACC), the program's tile is two halves of HM = BM / 2 features of dy, each with its
    accumulator and its product on the same tile of x, and each half reads its values of the buffer, adds its sums
    and stores them before the other does.  With one accumulator a thread holds the BM x BN sums and the buffer's
    tile beside them: 255 registers, the limit, and 408 B of its values on its stack for the tile of 128 x 128 (344 B
    for 128 x 256); the halves leave 32 B there (88 B), and the (25024, 2048) weight's sums are added at 2,048 rows
    in 3.1 ms instead of 4.0.  The sums are the same elements in the same order: the same bits.

    The row count is not specialized: a kernel compiled for the constant 1 has no loop over the row tiles, and the
    compiler then merges the product with the addition to the stored values into one tensor-core operation (its
    addition truncates: an fp32 step off the fp32 addition the contract names)."""
    pid = tl.program_id(0)
    nm = tl.cdiv(N, BM)
    nn = tl.cdiv(K, BN)
    if NFAST:
        pm = pid % nm
        pn = pid // nm
    else:
        pm = pid // nn
        pn = pid % nn
    cols = pn * BN + tl.arange(0, BN)
    rr = tl.arange(0, BR)
    # features past the end are read under a mask, never under a clamped index: the features are the direction the
    # tiles are contiguous in.  dy has P >= N features: its tile is read up to P (the sums past N are stored nowhere)
    bp = X + rr.to(tl.int64)[:, None] * s_x + cols[None, :]                   # (BR, BN): element [r, k] = x[r, k]
    if ACC:
        f0 = pm * BM + tl.arange(0, HM)
        f1 = f0 + HM
        ap0 = DY + f0[:, None] + (rr.to(tl.int64) * s_dy)[None, :]            # (HM, BR): element [m, r] = dy[r, m]
        ap1 = DY + f1[:, None] + (rr.to(tl.int64) * s_dy)[None, :]
        acc0 = tl.zeros([HM, BN], tl.float32)
        acc1 = tl.zeros([HM, BN], tl.float32)
        for r0 in range(0, R, BR):
            a0 = _dy_tile(ap0, s_dy, f0, P, r0, rr, R, RTAIL, MTAIL)
            a1 = _dy_tile(ap1, s_dy, f1, P, r0, rr, R, RTAIL, MTAIL)
            b = _x_tile(bp, s_x, cols, K, r0, rr, R, RTAIL, NTAIL)
            acc0 = tl.dot(a0, b, acc0)
            acc1 = tl.dot(a1, b, acc1)
        op0 = OUT + f0.to(tl.int64)[:, None] * K + cols[None, :]
        m0 = (f0 < N)[:, None] & (cols < K)[None, :]
        tl.store(op0, tl.load(op0, mask=m0, other=0.0) + acc0, mask=m0)
        op1 = OUT + f1.to(tl.int64)[:, None] * K + cols[None, :]
        m1 = (f1 < N)[:, None] & (cols < K)[None, :]
        tl.store(op1, tl.load(op1, mask=m1, other=0.0) + acc1, mask=m1)
    else:
        feats = pm * BM + tl.arange(0, BM)
        ap = DY + feats[:, None] + (rr.to(tl.int64) * s_dy)[None, :]          # (BM, BR): element [m, r] = dy[r, m]
        acc = tl.zeros([BM, BN], tl.float32)
        for r0 in range(0, R, BR):
            a = _dy_tile(ap, s_dy, feats, P, r0, rr, R, RTAIL, MTAIL)
            b = _x_tile(bp, s_x, cols, K, r0, rr, R, RTAIL, NTAIL)
            acc = tl.dot(a, b, acc)
        op = OUT + feats.to(tl.int64)[:, None] * K + cols[None, :]
        tl.store(op, acc, mask=(feats < N)[:, None] & (cols < K)[None, :])


# ================================================================================================ launchers
def _wgrad_gemm(dy: torch.Tensor, x: torch.Tensor, n: int, out: torch.Tensor, accumulate: bool,
                tile=None, nfast: Optional[bool] = None) -> torch.Tensor:
    """The kernel on the checked operands of :func:`weight_grad` and a contiguous ``out``, under the tile of
    :func:`product_tile` (or ``tile``) and the program order of the fewer feature tiles (or ``nfast``)."""
    rows, k = int(x.shape[0]), int(x.shape[1])
    p = int(dy.shape[1])
    bm, bn, br, nw, st = product_tile(n, k, rows) if tile is None else tile
    nm, nn = triton.cdiv(n, bm), triton.cdiv(k, bn)
    if nm * nn:
        with torch.cuda.device(dy.device):
            _wgrad_kernel[(nm * nn,)](dy, x, out, rows, p, n, k, int(dy.stride(0)), int(x.stride(0)),
                                      BM=bm, HM=bm // 2, BN=bn, BR=br,
                                      NFAST=(nm < nn) if nfast is None else bool(nfast),
                                      RTAIL=bool(rows % br), MTAIL=nm * bm > p, NTAIL=bool(k % bn),
                                      ACC=bool(accumulate), num_warps=nw, num_stages=st)
    torch.autograd.graph.increment_version(out)                    # as the out= GEMM: saved copies of out see it
    return out


def chunks(n: int, k: int, rows: int) -> int:
    """S, the row chunks of the weight gradient of an (n, K) weight over ``rows`` rows (1: one cuBLAS GEMM)."""
    tiles = triton.cdiv(n, 128) * triton.cdiv(k, 128)
    if tiles * 1024 > WG_TILES_PER_KROW * rows:
        return 1
    length = 1024 if (min(n, k) <= WG_NARROW or tiles <= 4) else 2048
    if rows < 2 * length:
        return 1
    s = min(WG_MAX_CHUNKS, 1 << ((rows // length).bit_length() - 1))
    while s > 1 and s * tiles > WG_MAX_PROGRAMS:
        s //= 2
    return s if s >= 2 and rows % s == 0 else 1


def takes_product(n: int, k: int, rows: int) -> bool:
    """Whether the GB10's product kernel computes the weight gradient of an (n, K) weight over ``rows`` rows, written
    or added into the buffer: a product :func:`chunks` leaves one GEMM, of at least ``WG_GEMM_MIN_TILES`` tiles of
    128 x 128, over at least ``WG_GEMM_MIN_ROWS`` rows (the rule measured on the weight-gradient shapes of the four
    README scales at 1,024 to 16,384 rows)."""
    tiles = triton.cdiv(n, 128) * triton.cdiv(k, 128)
    return rows >= WG_GEMM_MIN_ROWS and tiles >= WG_GEMM_MIN_TILES and chunks(n, k, rows) == 1


def product_tile(n: int, k: int, rows: int) -> tuple:
    """The product kernel's tile (BM, BN, BR, warps, stages) for the weight gradient of an (n, K) weight over ``rows``
    rows: ``WG_GEMM_WIDE_TILE`` for a product of at least ``WG_GEMM_WIDE_MIN_TILES`` tiles of 128 x 128 whose K is at
    least the wide tile's features and whose narrower operand is more than ``WG_GEMM_WIDE_BYTES`` over the rows
    (2 min(n, K) rows bytes of bf16) -- or exactly that for a product of ``WG_GEMM_LONG_TILES`` tiles or more; else
    ``WG_GEMM_TILE``."""
    tiles = triton.cdiv(n, 128) * triton.cdiv(k, 128)
    if tiles < WG_GEMM_WIDE_MIN_TILES or k < WG_GEMM_WIDE_TILE[1]:
        return WG_GEMM_TILE
    size = 2 * min(n, k) * rows
    if size > WG_GEMM_WIDE_BYTES or (size == WG_GEMM_WIDE_BYTES and tiles >= WG_GEMM_LONG_TILES):
        return WG_GEMM_WIDE_TILE
    return WG_GEMM_TILE


def weight_grad(dy: torch.Tensor, x: torch.Tensor, n: int, out: Optional[torch.Tensor] = None,
                accumulate: bool = False) -> torch.Tensor:
    """``dy[:, :n]^T x`` in fp32: ``dy`` (rows, P) bf16 with unit last stride (P >= n), ``x`` (rows, K) bf16 with unit
    last stride, both CUDA tensors on one device; written into ``out`` (an fp32 (n, K) tensor on their device that is
    not a negative view, a new one when None), or added into it with ``accumulate``.  Returns ``out``.  Products where
    :func:`chunks` gives S >= 2 (and ``out`` is contiguous) run as S chunk products and one partial sum; on the GB10
    those of :func:`takes_product` (and a contiguous ``out``) run in the product kernel; the others are one cuBLAS
    GEMM (``torch.mm`` / ``torch.addmm`` with ``out_dtype=float32``).  The arguments are checked on every path."""
    require_cuda(dy, "weight_grad")
    if dy.dim() != 2 or x.dim() != 2 or dy.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 \
            or int(dy.shape[0]) != int(x.shape[0]) or int(dy.shape[1]) < n or dy.stride(1) != 1 or x.stride(1) != 1 \
            or x.device != dy.device:
        raise RuntimeError(f"neuronspark.weight_grad: dy (rows, >= {n}) and x (rows, K) bf16 with unit last strides on "
                           f"one device, got {dy.dtype} {tuple(dy.shape)} {tuple(dy.stride())}, {x.dtype} "
                           f"{tuple(x.shape)} {tuple(x.stride())}")
    rows, k = int(x.shape[0]), int(x.shape[1])
    if out is None:
        if accumulate:
            raise RuntimeError("neuronspark.weight_grad: accumulate needs out")
        out = torch.empty((n, k), dtype=torch.float32, device=x.device)
    elif out.dtype != torch.float32 or tuple(out.shape) != (n, k) or out.device != dy.device or out.is_neg():
        raise RuntimeError(f"neuronspark.weight_grad: out must be an fp32 ({n}, {k}) tensor on {dy.device} that is not "
                           f"a negative view, got {out.dtype} {tuple(out.shape)} on {out.device}")
    s = chunks(n, k, rows) if out.is_contiguous() else 1
    if s == 1:
        if out.is_contiguous() and takes_product(n, k, rows) and is_gb10(dy.device):
            return _wgrad_gemm(dy, x, n, out, accumulate)
        if accumulate:
            torch.addmm(out, dy[:, :n].t(), x, out_dtype=torch.float32, out=out)
        else:
            torch.mm(dy[:, :n].t(), x, out_dtype=torch.float32, out=out)
        return out
    c = rows // s
    ps = torch.bmm(dy[:, :n].reshape(s, c, n).transpose(1, 2), x.reshape(s, c, k), out_dtype=torch.float32)
    nk = n * k
    with torch.cuda.device(dy.device):
        _sum_partials_kernel[(triton.cdiv(nk, SUM_BLOCK),)](ps, out, nk, S=s, ACC=bool(accumulate), BLOCK=SUM_BLOCK,
                                                             num_warps=SUM_WARPS)
    torch.autograd.graph.increment_version(out)                    # as the out= GEMM: saved copies of out see it
    return out


# ================================================================================================ reference
def weight_grad_ref(dy: torch.Tensor, x: torch.Tensor, n: int, out: Optional[torch.Tensor] = None,
                    accumulate: bool = False) -> torch.Tensor:
    """:func:`weight_grad` in float64: the bf16 operands' products summed in float64, rounded to fp32, then written into
    ``out`` or added into it in fp32 (a new tensor; ``out`` is not modified)."""
    g = (dy[:, :n].double().t() @ x.double()).float()
    if accumulate:
        return out + g
    return g
