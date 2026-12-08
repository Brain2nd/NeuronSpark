"""The hippocampal layers' fused pool read (:mod:`neuronspark.ops.pool_read`) on a GPU without tensor memory (the
GB10, compute capability 12.1): the forward and the three backward kernels in plain Triton on ``mma.sync``.

The launchers take the operands of the Gluon launchers (:mod:`neuronspark.ops.gluon.pool_read_fwd`,
:mod:`neuronspark.ops.gluon.pool_read_bwd`) in the operator's launch form, one key slot per query head (H key heads =
H query heads; :func:`neuronspark.ops.pool_read.key_slots`), and return their results:

* ``pool_read_fwd_triton(q16, k16, gv, cum_t, ktok_t, qtok, slots, ordmask, scale)`` -> (out bf16, out fp32, lse): one
  program per (block of query rows, b, head), over the key tiles up to the diagonal: ``S = Q K_j^T``, the bias of the
  tile, the online softmax with ``exp2``, P as two bf16 pieces into the value product, the accumulator rescaled by
  every new row maximum; ``out = O / l`` in bf16 and fp32, the row log-sum-exp;
* ``pool_read_dv_triton`` -> dgv (T, B, H, dv) fp32: one program per (block of key rows, b, head); per step (a block
  of query rows) ``S^T = K Q^T``, ``P^T = exp2((scale S^T + bias^T - lse) log2 e)``, ``dV += P2^T dO``,
  ``dV += P1^T dO``;
* ``pool_read_dk_triton`` -> (dk fp32, dcum fp32, the beta-slot sums): the same decomposition with
  ``dP^T = V dO^T``, ``dS^T = P^T (dP^T - D)``, ``dK = scale (dS2^T Q + dS1^T Q)``, the row sums of ``dS^T`` (the clock
  gradient is their negative) and the matched ``dS^T`` per order (the beta sums, per key row, reduced afterwards);
* ``pool_read_dq_triton`` -> dq fp32: one program per (block of query rows, b, head); per key tile ``S = Q K^T``,
  ``dP = dO V^T``, ``dS = P (dP - D)``, ``dQ = scale (dS2 K + dS1 K)``.

The programs of a kernel are ordered by (b, head): all blocks of one (b, head), the longest first, before the blocks
of the next.  The GPU then works on a few (b, head) at a time, whose keys and values (T x 256 bf16 each) stay in its
cache; ordered by block across the (b, head), the tiles of every (b, head) would be in use at once.

Numerics: the expressions, the operand dtypes and the rounding points of the Gluon kernels -- the window term
``X = ((m_2 beta_2 + m_3 beta_3) + m_4 beta_4)`` in fp32 from +0 (the orders in ``ordmask``), zero where j > t - 1;
``bias = bf16((cum_t - cum_j) + X)``; bf16 q, k, v with fp32 accumulation; P and dS as two bf16 pieces
(``x1 = bf16(x)``, ``x2 = bf16(x - x1)``), the second piece's product first; ``exp2`` of the log2e-scaled scores.  The
fp32 accumulation order of a product is the tensor cores' (``mma.sync`` here).  The causal masks are applied on every
tile (off the diagonal they change no value).  Checked with the per-operator tolerance rule of
:mod:`neuronspark.utils.testing` against :func:`neuronspark.ops.pool_read.pool_read_ref`.

A program holds its fp32 accumulator (its rows x 256) in registers and its operand tiles in shared memory (101,376 B
a program on the GB10; two programs run on an SM when each takes half of that or less).

The forward and the value gradient form every product in blocks of 64 columns: the score product over the head width
(the blocks in the order of the columns: the chain of tensor-core steps of the one product) and the accumulator over
the value width (a column's chain is its own).  Every product's result is then at least as tall as wide, and the
compiler lays the warps along the rows, 16 rows a warp: the row reductions of the softmax stay inside a warp, P passes
from the score product to the value product in registers, and the step's tiles are copied into shared memory
asynchronously, one step ahead.  (With the accumulator as one rows x 256 tensor the warps lie along its columns: the
row reductions and P cross the warps through shared memory, and every warp loads the whole first operand.)  A program
of 64 rows with steps of 16 rows takes 49,472 B.

The key and the query gradient hold one rows x 256 accumulator.  Their products whose long dimension is the value
width and that are not accumulators (``dP = dO V^T``, ``dP^T = V dO^T``) are formed over blocks of
``READ_VALUE_BLOCK`` value columns, in the order of the columns.  The step's tile is an operand of two products with
different contraction indices (``S`` over the head width, ``dK`` / ``dQ`` over the step's rows), so it is in shared
memory twice, beside the program's own tiles (keys and values, or queries and the output's gradient) and the two dS
pieces: at 64 rows a program and 64 rows a step that is more than a program has (131,072 B measured with value
blocks of 64 columns), so these two kernels run 32 rows a program.

Contract: contiguous operands of the dtypes above, dk and dv 64, 128 or 256, T % 4 == 0 (the operator's contract on
every GPU), 1 to 4 window entries, slots (H, 5).  No host synchronisation: the kernels run inside captured CUDA
graphs.

Launch constants, per kernel (rows per program, rows of the other side per step, warps, pipeline stages):
``READ_FWD`` and ``READ_DV`` (64, 16, 4, 2), ``READ_DK`` (32, 64, 8, 1), ``READ_DQ`` (32, 32, 4, 2);
``READ_VALUE_BLOCK`` 256.
"""
from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from neuronspark.ops.triton import require_cuda

__all__ = ["READ_FWD", "READ_DV", "READ_DK", "READ_DQ", "READ_VALUE_BLOCK", "READ_SLOTS",
           "pool_read_fwd_triton", "pool_read_dv_triton", "pool_read_dk_triton", "pool_read_dq_triton"]

# ------------------------------------------------------------------------------------------------ launch constants
# per kernel: rows per program (query rows: forward, query gradient; key rows: value and key gradients), rows of the
# other side per step, warps, pipeline stages
READ_FWD = (64, 16, 4, 2)
READ_DV = (64, 16, 4, 2)
READ_DK = (32, 64, 8, 1)
READ_DQ = (32, 32, 4, 2)
READ_VALUE_BLOCK = 256   # value columns per block of the dP products (key and query gradients)
READ_SLOTS = 5           # beta slots per head (slot n = order n; slot 0 unused): neuronspark.ops.pool_read.NB

LOG2E = tl.constexpr(1.4426950408889634)


# ------------------------------------------------------------------------------------------------ tile helpers
@triton.jit
def _window_term(r0, r1, r2, r3, c0, c1, c2, c3, beta1, beta2, beta3, beta4, BR: tl.constexpr, BC: tl.constexpr,
                 ORDMASK: tl.constexpr, NMAX: tl.constexpr):
    """(x, m1, m2, m3, m4): the (BR, BC) fp32 induction term ``((m_1 beta_1 + m_2 beta_2) + ..)`` from +0 over the
    orders in ORDMASK, and the order masks (false for an order not in ORDMASK), from the id windows of the rows
    r0..r3 and of the columns c0..c3 (the order-n match: the first n entries equal)."""
    run = r0[:, None] == c0[None, :]
    none = run & (r0[:, None] < -2)
    m1 = none
    m2 = none
    m3 = none
    m4 = none
    x = tl.zeros([BR, BC], tl.float32)
    if (ORDMASK >> 1) & 1:
        x = x + tl.where(run, beta1, 0.0)
        m1 = run
    if NMAX > 1:
        run = run & (r1[:, None] == c1[None, :])
        if (ORDMASK >> 2) & 1:
            x = x + tl.where(run, beta2, 0.0)
            m2 = run
    if NMAX > 2:
        run = run & (r2[:, None] == c2[None, :])
        if (ORDMASK >> 3) & 1:
            x = x + tl.where(run, beta3, 0.0)
            m3 = run
    if NMAX > 3:
        run = run & (r3[:, None] == c3[None, :])
        if (ORDMASK >> 4) & 1:
            x = x + tl.where(run, beta4, 0.0)
            m4 = run
    return x, m1, m2, m3, m4


@triton.jit
def _query_major_item(T, B, H, BM: tl.constexpr, BN: tl.constexpr):
    """(query block, b, head, key tiles) of this program: the (b, head) one after another, the blocks of a (b, head)
    the longest first."""
    pid = tl.program_id(0)
    nblk = tl.cdiv(T, BM)
    bh = pid // nblk
    mt = nblk - 1 - pid % nblk
    return mt, bh // H, bh % H, tl.cdiv(tl.minimum((mt + 1) * BM, T), BN)


@triton.jit
def _key_major_item(T, B, H, BNK: tl.constexpr, BMQ: tl.constexpr):
    """(key block, b, head, first query tile, query tiles) of this program: the (b, head) one after another, the
    blocks of a (b, head) the longest first."""
    pid = tl.program_id(0)
    nblk = tl.cdiv(T, BNK)
    bh = pid // nblk
    kt = pid % nblk
    return kt, bh // H, bh % H, (kt * BNK) // BMQ, tl.cdiv(T, BMQ)


# ------------------------------------------------------------------------------------------------ forward
@triton.jit
def _fwd_kernel(Q, K, V, CUMT, KTOKT, QTOK, SLOTS, O, O32, LSE, T, B, H, scale,
                DK: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NMAX: tl.constexpr,
                NBS: tl.constexpr, ORDMASK: tl.constexpr):
    mt, b, i, n_kv = _query_major_item(T, B, H, BM, BN)
    b64 = b.to(tl.int64)
    bh64 = (b * H + i).to(tl.int64)
    ee = tl.arange(0, 64)
    t = mt * BM + tl.arange(0, BM)
    tm = t < T
    t64 = t.to(tl.int64)
    qp = Q + ((t64 * B + b) * H + i)[:, None] * DK + ee[None, :]
    q_a = tl.load(qp, mask=tm[:, None], other=0.0)
    q_b = q_a
    q_c = q_a
    q_d = q_a
    if DK > 64:
        q_b = tl.load(qp + 64, mask=tm[:, None], other=0.0)
    if DK > 128:
        q_c = tl.load(qp + 128, mask=tm[:, None], other=0.0)
        q_d = tl.load(qp + 192, mask=tm[:, None], other=0.0)
    cum_t = tl.load(CUMT + bh64 * T + t64, mask=tm, other=0.0)
    qrow = QTOK + (b64 * T + t64) * NMAX
    q0 = tl.load(qrow, mask=tm, other=-1)
    q1 = q0
    q2 = q0
    q3 = q0
    if NMAX > 1:
        q1 = tl.load(qrow + 1, mask=tm, other=-1)
    if NMAX > 2:
        q2 = tl.load(qrow + 2, mask=tm, other=-1)
    if NMAX > 3:
        q3 = tl.load(qrow + 3, mask=tm, other=-1)
    beta1 = tl.load(SLOTS + i * NBS + 1)
    beta2 = tl.load(SLOTS + i * NBS + 2)
    beta3 = tl.load(SLOTS + i * NBS + 3)
    beta4 = tl.load(SLOTS + i * NBS + 4)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc_a = tl.zeros([BM, 64], tl.float32)
    acc_b = tl.zeros([BM, 64], tl.float32)
    acc_c = tl.zeros([BM, 64], tl.float32)
    acc_d = tl.zeros([BM, 64], tl.float32)
    for j in range(n_kv):
        jj = j * BN + tl.arange(0, BN)
        jm = jj < T
        jj64 = jj.to(tl.int64)
        krow = ((jj64 * B + b) * H + i)[:, None]
        kp = K + krow * DK + ee[None, :]
        # S = Q K_j^T over the head width in blocks (the chain of the one product, in the order of the columns)
        k_a = tl.load(kp, mask=jm[:, None], other=0.0)
        s = tl.dot(q_a, tl.trans(k_a))
        if DK > 64:
            k_b = tl.load(kp + 64, mask=jm[:, None], other=0.0)
            s = tl.dot(q_b, tl.trans(k_b), s)
        if DK > 128:
            k_c = tl.load(kp + 128, mask=jm[:, None], other=0.0)
            s = tl.dot(q_c, tl.trans(k_c), s)
            k_d = tl.load(kp + 192, mask=jm[:, None], other=0.0)
            s = tl.dot(q_d, tl.trans(k_d), s)
        cum_j = tl.load(CUMT + bh64 * T + jj64, mask=jm, other=0.0)
        kcol = KTOKT + (b64 * NMAX) * T + jj64
        k0 = tl.load(kcol, mask=jm, other=-2)
        k1 = k0
        k2 = k0
        k3 = k0
        if NMAX > 1:
            k1 = tl.load(kcol + T, mask=jm, other=-2)
        if NMAX > 2:
            k2 = tl.load(kcol + 2 * T, mask=jm, other=-2)
        if NMAX > 3:
            k3 = tl.load(kcol + 3 * T, mask=jm, other=-2)
        x, _m1, _m2, _m3, _m4 = _window_term(q0, q1, q2, q3, k0, k1, k2, k3, beta1, beta2, beta3, beta4, BM, BN,
                                             ORDMASK, NMAX)
        x = tl.where(jj[None, :] <= t[:, None] - 1, x, 0.0)
        bias = ((cum_t[:, None] - cum_j[None, :]) + x).to(tl.bfloat16).to(tl.float32)
        sd = s * scale + bias
        sd = tl.where((jj[None, :] <= t[:, None]) & (jj[None, :] < T), sd, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sd, axis=1))
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        p = tl.exp2((sd - m_new[:, None]) * LOG2E)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p1 = p.to(tl.bfloat16)
        p2 = (p - p1.to(tl.float32)).to(tl.bfloat16)
        # the accumulator at the new maximum (at the first tile alpha = 0 and the accumulator is 0), in blocks of
        # value columns (a column's chain is its own)
        vp = V + krow * DV + ee[None, :]
        acc_a = acc_a * alpha[:, None]
        v_a = tl.load(vp, mask=jm[:, None], other=0.0)
        acc_a = tl.dot(p2, v_a, acc_a)
        acc_a = tl.dot(p1, v_a, acc_a)
        if DV > 64:
            acc_b = acc_b * alpha[:, None]
            v_b = tl.load(vp + 64, mask=jm[:, None], other=0.0)
            acc_b = tl.dot(p2, v_b, acc_b)
            acc_b = tl.dot(p1, v_b, acc_b)
        if DV > 128:
            acc_c = acc_c * alpha[:, None]
            v_c = tl.load(vp + 128, mask=jm[:, None], other=0.0)
            acc_c = tl.dot(p2, v_c, acc_c)
            acc_c = tl.dot(p1, v_c, acc_c)
            acc_d = acc_d * alpha[:, None]
            v_d = tl.load(vp + 192, mask=jm[:, None], other=0.0)
            acc_d = tl.dot(p2, v_d, acc_d)
            acc_d = tl.dot(p1, v_d, acc_d)
        m_i = m_new
    inv = 1.0 / l_i
    op = ((t64 * B + b) * H + i)[:, None] * DV + ee[None, :]
    oc = acc_a * inv[:, None]
    tl.store(O + op, oc.to(tl.bfloat16), mask=tm[:, None])
    tl.store(O32 + op, oc, mask=tm[:, None])
    if DV > 64:
        oc = acc_b * inv[:, None]
        tl.store(O + op + 64, oc.to(tl.bfloat16), mask=tm[:, None])
        tl.store(O32 + op + 64, oc, mask=tm[:, None])
    if DV > 128:
        oc = acc_c * inv[:, None]
        tl.store(O + op + 128, oc.to(tl.bfloat16), mask=tm[:, None])
        tl.store(O32 + op + 128, oc, mask=tm[:, None])
        oc = acc_d * inv[:, None]
        tl.store(O + op + 192, oc.to(tl.bfloat16), mask=tm[:, None])
        tl.store(O32 + op + 192, oc, mask=tm[:, None])
    tl.store(LSE + bh64 * T + t64, m_i + tl.log(l_i), mask=tm)


# ------------------------------------------------------------------------------------------------ value gradient
@triton.jit
def _dv_kernel(Q, K, DO, LSE, CUMT, QTOKT, KTOK, SLOTS, DGV, T, B, H, scale,
               DK: tl.constexpr, DV: tl.constexpr, BNK: tl.constexpr, BMQ: tl.constexpr, NMAX: tl.constexpr,
               NBS: tl.constexpr, ORDMASK: tl.constexpr):
    kt, b, i, qt0, nqt = _key_major_item(T, B, H, BNK, BMQ)
    b64 = b.to(tl.int64)
    bh64 = (b * H + i).to(tl.int64)
    ee = tl.arange(0, 64)
    j = kt * BNK + tl.arange(0, BNK)
    jm = j < T
    j64 = j.to(tl.int64)
    jrow = ((j64 * B + b) * H + i)[:, None]
    kp = K + jrow * DK + ee[None, :]
    k_a = tl.load(kp, mask=jm[:, None], other=0.0)
    k_b = k_a
    k_c = k_a
    k_d = k_a
    if DK > 64:
        k_b = tl.load(kp + 64, mask=jm[:, None], other=0.0)
    if DK > 128:
        k_c = tl.load(kp + 128, mask=jm[:, None], other=0.0)
        k_d = tl.load(kp + 192, mask=jm[:, None], other=0.0)
    cum_k = tl.load(CUMT + bh64 * T + j64, mask=jm, other=0.0)
    krow = KTOK + (b64 * T + j64) * NMAX
    k0 = tl.load(krow, mask=jm, other=-2)
    k1 = k0
    k2 = k0
    k3 = k0
    if NMAX > 1:
        k1 = tl.load(krow + 1, mask=jm, other=-2)
    if NMAX > 2:
        k2 = tl.load(krow + 2, mask=jm, other=-2)
    if NMAX > 3:
        k3 = tl.load(krow + 3, mask=jm, other=-2)
    beta1 = tl.load(SLOTS + i * NBS + 1)
    beta2 = tl.load(SLOTS + i * NBS + 2)
    beta3 = tl.load(SLOTS + i * NBS + 3)
    beta4 = tl.load(SLOTS + i * NBS + 4)
    acc_a = tl.zeros([BNK, 64], tl.float32)
    acc_b = tl.zeros([BNK, 64], tl.float32)
    acc_c = tl.zeros([BNK, 64], tl.float32)
    acc_d = tl.zeros([BNK, 64], tl.float32)
    for qt in range(qt0, nqt):
        tt = qt * BMQ + tl.arange(0, BMQ)
        ttm = tt < T
        tt64 = tt.to(tl.int64)
        trow = ((tt64 * B + b) * H + i)[:, None]
        qp = Q + trow * DK + ee[None, :]
        # S^T = K Q^T over the head width in blocks (the chain of the one product, in the order of the columns)
        q_a = tl.load(qp, mask=ttm[:, None], other=0.0)
        st = tl.dot(k_a, tl.trans(q_a))
        if DK > 64:
            q_b = tl.load(qp + 64, mask=ttm[:, None], other=0.0)
            st = tl.dot(k_b, tl.trans(q_b), st)
        if DK > 128:
            q_c = tl.load(qp + 128, mask=ttm[:, None], other=0.0)
            st = tl.dot(k_c, tl.trans(q_c), st)
            q_d = tl.load(qp + 192, mask=ttm[:, None], other=0.0)
            st = tl.dot(k_d, tl.trans(q_d), st)
        lse = tl.load(LSE + bh64 * T + tt64, mask=ttm, other=0.0)
        cum_q = tl.load(CUMT + bh64 * T + tt64, mask=ttm, other=0.0)
        qcol = QTOKT + (b64 * NMAX) * T + tt64
        q0 = tl.load(qcol, mask=ttm, other=-1)
        q1 = q0
        q2 = q0
        q3 = q0
        if NMAX > 1:
            q1 = tl.load(qcol + T, mask=ttm, other=-1)
        if NMAX > 2:
            q2 = tl.load(qcol + 2 * T, mask=ttm, other=-1)
        if NMAX > 3:
            q3 = tl.load(qcol + 3 * T, mask=ttm, other=-1)
        x, _m1, _m2, _m3, _m4 = _window_term(k0, k1, k2, k3, q0, q1, q2, q3, beta1, beta2, beta3, beta4, BNK, BMQ,
                                             ORDMASK, NMAX)
        x = tl.where(j[:, None] <= tt[None, :] - 1, x, 0.0)
        bias = ((cum_q[None, :] - cum_k[:, None]) + x).to(tl.bfloat16).to(tl.float32)
        p = tl.exp2(((st * scale + bias) - lse[None, :]) * LOG2E)
        p = tl.where((j[:, None] <= tt[None, :]) & (tt[None, :] < T), p, 0.0)
        p1 = p.to(tl.bfloat16)
        p2 = (p - p1.to(tl.float32)).to(tl.bfloat16)
        dp = DO + trow * DV + ee[None, :]
        d_a = tl.load(dp, mask=ttm[:, None], other=0.0)
        acc_a = tl.dot(p2, d_a, acc_a)
        acc_a = tl.dot(p1, d_a, acc_a)
        if DV > 64:
            d_b = tl.load(dp + 64, mask=ttm[:, None], other=0.0)
            acc_b = tl.dot(p2, d_b, acc_b)
            acc_b = tl.dot(p1, d_b, acc_b)
        if DV > 128:
            d_c = tl.load(dp + 128, mask=ttm[:, None], other=0.0)
            acc_c = tl.dot(p2, d_c, acc_c)
            acc_c = tl.dot(p1, d_c, acc_c)
            d_d = tl.load(dp + 192, mask=ttm[:, None], other=0.0)
            acc_d = tl.dot(p2, d_d, acc_d)
            acc_d = tl.dot(p1, d_d, acc_d)
    op = DGV + jrow * DV + ee[None, :]
    tl.store(op, acc_a, mask=jm[:, None])
    if DV > 64:
        tl.store(op + 64, acc_b, mask=jm[:, None])
    if DV > 128:
        tl.store(op + 128, acc_c, mask=jm[:, None])
        tl.store(op + 192, acc_d, mask=jm[:, None])


# ------------------------------------------------------------------------------------------------ key gradient
@triton.jit
def _dk_kernel(Q, K, V, DO, LSE, DELTA, CUMT, QTOKT, KTOK, SLOTS, DKO, DCUM, DBETA, T, B, H, scale,
               DK: tl.constexpr, DV: tl.constexpr, BNK: tl.constexpr, BMQ: tl.constexpr, CB: tl.constexpr,
               NMAX: tl.constexpr, NBS: tl.constexpr, ORDMASK: tl.constexpr):
    kt, b, i, qt0, nqt = _key_major_item(T, B, H, BNK, BMQ)
    b64 = b.to(tl.int64)
    bh64 = (b * H + i).to(tl.int64)
    dd = tl.arange(0, DK)
    j = kt * BNK + tl.arange(0, BNK)
    jm = j < T
    j64 = j.to(tl.int64)
    jrow = ((j64 * B + b) * H + i)[:, None]
    k = tl.load(K + jrow * DK + dd[None, :], mask=jm[:, None], other=0.0)
    cum_k = tl.load(CUMT + bh64 * T + j64, mask=jm, other=0.0)
    krow = KTOK + (b64 * T + j64) * NMAX
    k0 = tl.load(krow, mask=jm, other=-2)
    k1 = k0
    k2 = k0
    k3 = k0
    if NMAX > 1:
        k1 = tl.load(krow + 1, mask=jm, other=-2)
    if NMAX > 2:
        k2 = tl.load(krow + 2, mask=jm, other=-2)
    if NMAX > 3:
        k3 = tl.load(krow + 3, mask=jm, other=-2)
    beta1 = tl.load(SLOTS + i * NBS + 1)
    beta2 = tl.load(SLOTS + i * NBS + 2)
    beta3 = tl.load(SLOTS + i * NBS + 3)
    beta4 = tl.load(SLOTS + i * NBS + 4)
    col = tl.zeros([BNK], tl.float32)
    gb1 = tl.zeros([BNK], tl.float32)
    gb2 = tl.zeros([BNK], tl.float32)
    gb3 = tl.zeros([BNK], tl.float32)
    gb4 = tl.zeros([BNK], tl.float32)
    acc = tl.zeros([BNK, DK], tl.float32)
    for qt in range(qt0, nqt):
        tt = qt * BMQ + tl.arange(0, BMQ)
        ttm = tt < T
        tt64 = tt.to(tl.int64)
        trow = ((tt64 * B + b) * H + i)[:, None]
        qq = tl.load(Q + trow * DK + dd[None, :], mask=ttm[:, None], other=0.0)
        st = tl.dot(k, tl.trans(qq))
        # dP^T = V dO^T over the value columns in blocks (the chain of the one product, in the order of the columns)
        dpt = tl.zeros([BNK, BMQ], tl.float32)
        for c in tl.static_range(DV // CB):
            cb = c * CB + tl.arange(0, CB)
            vc = tl.load(V + jrow * DV + cb[None, :], mask=jm[:, None], other=0.0)
            dc = tl.load(DO + trow * DV + cb[None, :], mask=ttm[:, None], other=0.0)
            dpt = tl.dot(vc, tl.trans(dc), dpt)
        lse = tl.load(LSE + bh64 * T + tt64, mask=ttm, other=0.0)
        dlt = tl.load(DELTA + bh64 * T + tt64, mask=ttm, other=0.0)
        cum_q = tl.load(CUMT + bh64 * T + tt64, mask=ttm, other=0.0)
        qcol = QTOKT + (b64 * NMAX) * T + tt64
        q0 = tl.load(qcol, mask=ttm, other=-1)
        q1 = q0
        q2 = q0
        q3 = q0
        if NMAX > 1:
            q1 = tl.load(qcol + T, mask=ttm, other=-1)
        if NMAX > 2:
            q2 = tl.load(qcol + 2 * T, mask=ttm, other=-1)
        if NMAX > 3:
            q3 = tl.load(qcol + 3 * T, mask=ttm, other=-1)
        x, m1, m2, m3, m4 = _window_term(k0, k1, k2, k3, q0, q1, q2, q3, beta1, beta2, beta3, beta4, BNK, BMQ,
                                         ORDMASK, NMAX)
        past = j[:, None] <= tt[None, :] - 1
        x = tl.where(past, x, 0.0)
        bias = ((cum_q[None, :] - cum_k[:, None]) + x).to(tl.bfloat16).to(tl.float32)
        p = tl.exp2(((st * scale + bias) - lse[None, :]) * LOG2E)
        p = tl.where((j[:, None] <= tt[None, :]) & (tt[None, :] < T), p, 0.0)
        ds = p * (dpt - dlt[None, :])
        col = col + tl.sum(ds, axis=1)
        if (ORDMASK >> 1) & 1:
            gb1 = gb1 + tl.sum(tl.where(m1 & past, ds, 0.0), axis=1)
        if (ORDMASK >> 2) & 1:
            gb2 = gb2 + tl.sum(tl.where(m2 & past, ds, 0.0), axis=1)
        if (ORDMASK >> 3) & 1:
            gb3 = gb3 + tl.sum(tl.where(m3 & past, ds, 0.0), axis=1)
        if (ORDMASK >> 4) & 1:
            gb4 = gb4 + tl.sum(tl.where(m4 & past, ds, 0.0), axis=1)
        d1 = ds.to(tl.bfloat16)
        d2 = (ds - d1.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(d2, qq, acc)
        acc = tl.dot(d1, qq, acc)
    # the clock gradient (minus the row sums of dS^T) and the key row's beta sums
    tl.store(DCUM + (j64 * B + b) * H + i, -col, mask=jm)
    pb = DBETA + (bh64 * T + j64) * NBS
    tl.store(pb, tl.zeros([BNK], tl.float32), mask=jm)
    tl.store(pb + 1, gb1, mask=jm)
    tl.store(pb + 2, gb2, mask=jm)
    tl.store(pb + 3, gb3, mask=jm)
    tl.store(pb + 4, gb4, mask=jm)
    tl.store(DKO + jrow * DK + dd[None, :], acc * scale, mask=jm[:, None])


# ------------------------------------------------------------------------------------------------ query gradient
@triton.jit
def _dq_kernel(Q, K, V, DO, LSE, DELTA, CUMT, KTOKT, QTOK, SLOTS, DQO, T, B, H, scale,
               DK: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CB: tl.constexpr,
               NMAX: tl.constexpr, NBS: tl.constexpr, ORDMASK: tl.constexpr):
    mt, b, i, n_kv = _query_major_item(T, B, H, BM, BN)
    b64 = b.to(tl.int64)
    bh64 = (b * H + i).to(tl.int64)
    dd = tl.arange(0, DK)
    t = mt * BM + tl.arange(0, BM)
    tm = t < T
    t64 = t.to(tl.int64)
    trow = ((t64 * B + b) * H + i)[:, None]
    q = tl.load(Q + trow * DK + dd[None, :], mask=tm[:, None], other=0.0)
    cum_t = tl.load(CUMT + bh64 * T + t64, mask=tm, other=0.0)
    lse = tl.load(LSE + bh64 * T + t64, mask=tm, other=0.0)
    dlt = tl.load(DELTA + bh64 * T + t64, mask=tm, other=0.0)
    qrow = QTOK + (b64 * T + t64) * NMAX
    q0 = tl.load(qrow, mask=tm, other=-1)
    q1 = q0
    q2 = q0
    q3 = q0
    if NMAX > 1:
        q1 = tl.load(qrow + 1, mask=tm, other=-1)
    if NMAX > 2:
        q2 = tl.load(qrow + 2, mask=tm, other=-1)
    if NMAX > 3:
        q3 = tl.load(qrow + 3, mask=tm, other=-1)
    beta1 = tl.load(SLOTS + i * NBS + 1)
    beta2 = tl.load(SLOTS + i * NBS + 2)
    beta3 = tl.load(SLOTS + i * NBS + 3)
    beta4 = tl.load(SLOTS + i * NBS + 4)
    acc = tl.zeros([BM, DK], tl.float32)
    for j in range(n_kv):
        jj = j * BN + tl.arange(0, BN)
        jm = jj < T
        jj64 = jj.to(tl.int64)
        krow = ((jj64 * B + b) * H + i)[:, None]
        k = tl.load(K + krow * DK + dd[None, :], mask=jm[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k))
        # dP = dO V^T over the value columns in blocks (the chain of the one product, in the order of the columns)
        dp = tl.zeros([BM, BN], tl.float32)
        for c in tl.static_range(DV // CB):
            cb = c * CB + tl.arange(0, CB)
            dc = tl.load(DO + trow * DV + cb[None, :], mask=tm[:, None], other=0.0)
            vc = tl.load(V + krow * DV + cb[None, :], mask=jm[:, None], other=0.0)
            dp = tl.dot(dc, tl.trans(vc), dp)
        cum_k = tl.load(CUMT + bh64 * T + jj64, mask=jm, other=0.0)
        kcol = KTOKT + (b64 * NMAX) * T + jj64
        k0 = tl.load(kcol, mask=jm, other=-2)
        k1 = k0
        k2 = k0
        k3 = k0
        if NMAX > 1:
            k1 = tl.load(kcol + T, mask=jm, other=-2)
        if NMAX > 2:
            k2 = tl.load(kcol + 2 * T, mask=jm, other=-2)
        if NMAX > 3:
            k3 = tl.load(kcol + 3 * T, mask=jm, other=-2)
        x, _m1, _m2, _m3, _m4 = _window_term(q0, q1, q2, q3, k0, k1, k2, k3, beta1, beta2, beta3, beta4, BM, BN,
                                             ORDMASK, NMAX)
        x = tl.where(jj[None, :] <= t[:, None] - 1, x, 0.0)
        bias = ((cum_t[:, None] - cum_k[None, :]) + x).to(tl.bfloat16).to(tl.float32)
        p = tl.exp2(((s * scale + bias) - lse[:, None]) * LOG2E)
        p = tl.where((jj[None, :] <= t[:, None]) & (jj[None, :] < T) & tm[:, None], p, 0.0)
        ds = p * (dp - dlt[:, None])
        d1 = ds.to(tl.bfloat16)
        d2 = (ds - d1.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(d2, k, acc)
        acc = tl.dot(d1, k, acc)
    tl.store(DQO + trow * DK + dd[None, :], acc * scale, mask=tm[:, None])


# ------------------------------------------------------------------------------------------------ launchers
def _contract(what: str, operands, T: int, B: int, H: int, dk: int, dv: int, nmax: int, shapes) -> None:
    for name, x, dt in operands:
        if x.dtype != dt or not x.is_contiguous():
            raise RuntimeError(f"neuronspark.{what}: {name} must be a contiguous {dt} tensor")
    bad = [name for name, x, want in shapes if tuple(x.shape) != want]
    if bad or dk not in (64, 128, 256) or dv not in (64, 128, 256) or T % 4 or T < 4 or not 1 <= nmax <= 4:
        raise RuntimeError(f"neuronspark.{what}: shapes " + ", ".join(f"{n} {tuple(x.shape)}" for n, x, _ in shapes)
                           + f" for T {T} B {B} H {H} dk {dk} dv {dv} (one key slot per query head, T % 4 == 0, "
                           f"dk and dv 64, 128 or 256, 1 to 4 window entries, slots (H, {READ_SLOTS}))")


def pool_read_fwd_triton(q16: torch.Tensor, k16: torch.Tensor, gv: torch.Tensor, cum_t: torch.Tensor,
                         ktok_t: torch.Tensor, qtok: torch.Tensor, slots: torch.Tensor, ordmask: int, scale: float
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pool read's forward (see the module docstring): (out (T, B, H, dv) bf16, out32 fp32, lse (B, H, T)), from
    the bf16 queries / keys (T, B, H, dk), the tagged values (T, B, H, dv) bf16, the clocks transposed (B H, T) fp32,
    the key id windows transposed (B n_max, T) int32, the query id windows (B, T, n_max) int32 and the beta slots
    (H, 5) fp32."""
    require_cuda(q16, "pool_read_fwd_triton")
    T, B, H, dk = (int(s) for s in q16.shape)
    dv, nmax = int(gv.shape[-1]), int(qtok.shape[-1])
    _contract("pool_read_fwd_triton",
              (("q16", q16, torch.bfloat16), ("k16", k16, torch.bfloat16), ("gv", gv, torch.bfloat16),
               ("cum_t", cum_t, torch.float32), ("ktok_t", ktok_t, torch.int32), ("qtok", qtok, torch.int32),
               ("slots", slots, torch.float32)), T, B, H, dk, dv, nmax,
              (("q16", q16, (T, B, H, dk)), ("k16", k16, (T, B, H, dk)), ("gv", gv, (T, B, H, dv)),
               ("cum_t", cum_t, (B * H, T)), ("ktok_t", ktok_t, (B * nmax, T)), ("qtok", qtok, (B, T, nmax)),
               ("slots", slots, (H, READ_SLOTS))))
    dev = q16.device
    out = torch.empty((T, B, H, dv), dtype=torch.bfloat16, device=dev)
    out32 = torch.empty((T, B, H, dv), dtype=torch.float32, device=dev)
    lse = torch.empty((B, H, T), dtype=torch.float32, device=dev)
    rows, step, warps, stages = READ_FWD
    grid = (triton.cdiv(T, rows) * B * H,)
    with torch.cuda.device(dev.index):
        _fwd_kernel[grid](q16, k16, gv, cum_t, ktok_t, qtok, slots, out, out32, lse, T, B, H, float(scale),
                          DK=dk, DV=dv, BM=rows, BN=step, NMAX=nmax, NBS=READ_SLOTS, ORDMASK=int(ordmask),
                          num_warps=warps, num_stages=stages)
    return out, out32, lse


def pool_read_dv_triton(q16: torch.Tensor, k16: torch.Tensor, do16: torch.Tensor, lse: torch.Tensor,
                        cum_t: torch.Tensor, qtok_t: torch.Tensor, ktok: torch.Tensor, slots: torch.Tensor,
                        ordmask: int, scale: float, dv: int) -> torch.Tensor:
    """The tagged values' gradient (T, B, H, dv) fp32 of the pool read (see the module docstring): q16 / k16
    (T, B, H, dk) bf16, do16 (T, B, H, dv) bf16, lse (B, H, T) fp32, cum_t (B H, T) fp32, qtok_t (B n_max, T) int32,
    ktok (B, T, n_max) int32, slots (H, 5) fp32."""
    require_cuda(q16, "pool_read_dv_triton")
    T, B, H, dk = (int(s) for s in q16.shape)
    dv, nmax = int(dv), int(ktok.shape[-1])
    _contract("pool_read_dv_triton",
              (("q16", q16, torch.bfloat16), ("k16", k16, torch.bfloat16), ("do16", do16, torch.bfloat16),
               ("lse", lse, torch.float32), ("cum_t", cum_t, torch.float32), ("qtok_t", qtok_t, torch.int32),
               ("ktok", ktok, torch.int32), ("slots", slots, torch.float32)), T, B, H, dk, dv, nmax,
              (("q16", q16, (T, B, H, dk)), ("k16", k16, (T, B, H, dk)), ("do16", do16, (T, B, H, dv)),
               ("lse", lse, (B, H, T)), ("cum_t", cum_t, (B * H, T)), ("qtok_t", qtok_t, (B * nmax, T)),
               ("ktok", ktok, (B, T, nmax)), ("slots", slots, (H, READ_SLOTS))))
    dgv = torch.empty((T, B, H, dv), dtype=torch.float32, device=q16.device)
    rows, step, warps, stages = READ_DV
    grid = (triton.cdiv(T, rows) * B * H,)
    with torch.cuda.device(q16.device.index):
        _dv_kernel[grid](q16, k16, do16, lse, cum_t, qtok_t, ktok, slots, dgv, T, B, H, float(scale),
                         DK=dk, DV=dv, BNK=rows, BMQ=step, NMAX=nmax, NBS=READ_SLOTS, ORDMASK=int(ordmask),
                         num_warps=warps, num_stages=stages)
    return dgv


def pool_read_dk_triton(q16: torch.Tensor, k16: torch.Tensor, gv: torch.Tensor, do16: torch.Tensor, lse: torch.Tensor,
                        delta: torch.Tensor, cum_t: torch.Tensor, qtok_t: torch.Tensor, ktok: torch.Tensor,
                        slots: torch.Tensor, ordmask: int, scale: float):
    """(dk (T, B, H, dk) fp32, dcum (T, B, H) fp32, beta-slot sums (H, 5) fp32) of the pool read (see the module
    docstring): as :func:`pool_read_dv_triton`, with the tagged values gv (T, B, H, dv) bf16 and D (B, H, T) fp32."""
    require_cuda(q16, "pool_read_dk_triton")
    T, B, H, dk = (int(s) for s in q16.shape)
    dv, nmax = int(gv.shape[-1]), int(ktok.shape[-1])
    _contract("pool_read_dk_triton",
              (("q16", q16, torch.bfloat16), ("k16", k16, torch.bfloat16), ("gv", gv, torch.bfloat16),
               ("do16", do16, torch.bfloat16), ("lse", lse, torch.float32), ("delta", delta, torch.float32),
               ("cum_t", cum_t, torch.float32), ("qtok_t", qtok_t, torch.int32), ("ktok", ktok, torch.int32),
               ("slots", slots, torch.float32)), T, B, H, dk, dv, nmax,
              (("q16", q16, (T, B, H, dk)), ("k16", k16, (T, B, H, dk)), ("gv", gv, (T, B, H, dv)),
               ("do16", do16, (T, B, H, dv)), ("lse", lse, (B, H, T)), ("delta", delta, (B, H, T)),
               ("cum_t", cum_t, (B * H, T)), ("qtok_t", qtok_t, (B * nmax, T)), ("ktok", ktok, (B, T, nmax)),
               ("slots", slots, (H, READ_SLOTS))))
    dev = q16.device
    dkk = torch.empty((T, B, H, dk), dtype=torch.float32, device=dev)
    dcum = torch.empty((T, B, H), dtype=torch.float32, device=dev)
    part = torch.empty((B * H, T, READ_SLOTS), dtype=torch.float32, device=dev)
    rows, step, warps, stages = READ_DK
    grid = (triton.cdiv(T, rows) * B * H,)
    with torch.cuda.device(dev.index):
        _dk_kernel[grid](q16, k16, gv, do16, lse, delta, cum_t, qtok_t, ktok, slots, dkk, dcum, part, T, B, H,
                         float(scale), DK=dk, DV=dv, BNK=rows, BMQ=step, CB=min(READ_VALUE_BLOCK, dv), NMAX=nmax,
                         NBS=READ_SLOTS, ORDMASK=int(ordmask), num_warps=warps, num_stages=stages)
    return dkk, dcum, part.view(B, H, T, READ_SLOTS).sum(dim=(0, 2))


def pool_read_dq_triton(q16: torch.Tensor, k16: torch.Tensor, gv: torch.Tensor, do16: torch.Tensor, lse: torch.Tensor,
                        delta: torch.Tensor, cum_t: torch.Tensor, ktok_t: torch.Tensor, qtok: torch.Tensor,
                        slots: torch.Tensor, ordmask: int, scale: float) -> torch.Tensor:
    """The queries' gradient (T, B, H, dk) fp32 of the pool read (see the module docstring), with the key id windows
    transposed ktok_t (B n_max, T) int32 and the query id windows qtok (B, T, n_max) int32."""
    require_cuda(q16, "pool_read_dq_triton")
    T, B, H, dk = (int(s) for s in q16.shape)
    dv, nmax = int(gv.shape[-1]), int(qtok.shape[-1])
    _contract("pool_read_dq_triton",
              (("q16", q16, torch.bfloat16), ("k16", k16, torch.bfloat16), ("gv", gv, torch.bfloat16),
               ("do16", do16, torch.bfloat16), ("lse", lse, torch.float32), ("delta", delta, torch.float32),
               ("cum_t", cum_t, torch.float32), ("ktok_t", ktok_t, torch.int32), ("qtok", qtok, torch.int32),
               ("slots", slots, torch.float32)), T, B, H, dk, dv, nmax,
              (("q16", q16, (T, B, H, dk)), ("k16", k16, (T, B, H, dk)), ("gv", gv, (T, B, H, dv)),
               ("do16", do16, (T, B, H, dv)), ("lse", lse, (B, H, T)), ("delta", delta, (B, H, T)),
               ("cum_t", cum_t, (B * H, T)), ("ktok_t", ktok_t, (B * nmax, T)), ("qtok", qtok, (B, T, nmax)),
               ("slots", slots, (H, READ_SLOTS))))
    dq = torch.empty((T, B, H, dk), dtype=torch.float32, device=q16.device)
    rows, step, warps, stages = READ_DQ
    grid = (triton.cdiv(T, rows) * B * H,)
    with torch.cuda.device(q16.device.index):
        _dq_kernel[grid](q16, k16, gv, do16, lse, delta, cum_t, ktok_t, qtok, slots, dq, T, B, H, float(scale),
                         DK=dk, DV=dv, BM=rows, BN=step, CB=min(READ_VALUE_BLOCK, dv), NMAX=nmax, NBS=READ_SLOTS,
                         ORDMASK=int(ordmask), num_warps=warps, num_stages=stages)
    return dq
