"""Educational tiled attention: forward + backward + torch.autograd.Function.

Supports contiguous [B, H, N, D] self-attention, D in {16, 32, 64, 128},
FP32/FP16/BF16, optional causal mask, no dropout, no higher-order gradients.
GPU: python flashattention.py --check
CPU diagnostic: TRITON_INTERPRET=1 python flashattention.py --check --device cpu
"""
import argparse
import os

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _forward(Q, K, V, O, LSE, N: tl.constexpr, D: tl.constexpr,
             SCALE: tl.constexpr, CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    ds = tl.arange(0, D)
    q = tl.load(Q + bh * N * D + rows[:, None] * D + ds[None, :],
                mask=rows[:, None] < N, other=0)
    m = tl.full((BLOCK,), -float('inf'), tl.float32)
    l = tl.zeros((BLOCK,), tl.float32)
    acc = tl.zeros((BLOCK, D), tl.float32)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        kt = tl.load(K + bh * N * D + cols[None, :] * D + ds[:, None],
                     mask=cols[None, :] < N, other=0)
        v = tl.load(V + bh * N * D + cols[:, None] * D + ds[None, :],
                    mask=cols[:, None] < N, other=0)
        s = tl.dot(q, kt, input_precision='ieee') * SCALE
        valid = (rows[:, None] < N) & (cols[None, :] < N)
        if CAUSAL:
            valid = valid & (cols[None, :] <= rows[:, None])
        s = tl.where(valid, s, -float('inf'))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        # Padded rows are entirely masked: avoid -inf - (-inf).
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l = alpha * l + tl.sum(p, axis=1)
        acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v, input_precision='ieee')
        m = m_new
    l_safe = tl.maximum(l, 1e-20)
    tl.store(O + bh * N * D + rows[:, None] * D + ds[None, :],
             acc / l_safe[:, None], mask=rows[:, None] < N)
    tl.store(LSE + bh * N + rows, m + tl.log(l_safe), mask=rows < N)


@triton.jit
def _delta(O, DO, DELTA, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    ds = tl.arange(0, D)
    offsets = bh * N * D + rows[:, None] * D + ds[None, :]
    o = tl.load(O + offsets, mask=rows[:, None] < N, other=0).to(tl.float32)
    do = tl.load(DO + offsets, mask=rows[:, None] < N, other=0).to(tl.float32)
    tl.store(DELTA + bh * N + rows, tl.sum(o * do, axis=1), mask=rows < N)


@triton.jit
def _backward_dq(Q, K, V, DO, LSE, DELTA, DQ, N: tl.constexpr,
                 D: tl.constexpr, SCALE: tl.constexpr,
                 CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    ds = tl.arange(0, D)
    offsets = bh * N * D + rows[:, None] * D + ds[None, :]
    q = tl.load(Q + offsets, mask=rows[:, None] < N, other=0)
    do = tl.load(DO + offsets, mask=rows[:, None] < N, other=0)
    lse = tl.load(LSE + bh * N + rows, mask=rows < N, other=0)
    delta = tl.load(DELTA + bh * N + rows, mask=rows < N, other=0)
    dq = tl.zeros((BLOCK, D), tl.float32)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        kt = tl.load(K + bh * N * D + cols[None, :] * D + ds[:, None],
                     mask=cols[None, :] < N, other=0)
        vt = tl.load(V + bh * N * D + cols[None, :] * D + ds[:, None],
                     mask=cols[None, :] < N, other=0)
        s = tl.dot(q, kt, input_precision='ieee') * SCALE
        valid = (rows[:, None] < N) & (cols[None, :] < N)
        if CAUSAL:
            valid = valid & (cols[None, :] <= rows[:, None])
        p = tl.exp(tl.where(valid, s - lse[:, None], -float('inf')))
        dp = tl.dot(do, vt, input_precision='ieee')
        dscores = p * (dp - delta[:, None])
        dq += tl.dot(dscores.to(q.dtype), tl.trans(kt), input_precision='ieee') * SCALE
    tl.store(DQ + offsets, dq, mask=rows[:, None] < N)


@triton.jit
def _backward_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, N: tl.constexpr,
                   D: tl.constexpr, SCALE: tl.constexpr,
                   CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    ds = tl.arange(0, D)
    offsets_t = bh * N * D + cols[None, :] * D + ds[:, None]
    kt = tl.load(K + offsets_t, mask=cols[None, :] < N, other=0)
    vt = tl.load(V + offsets_t, mask=cols[None, :] < N, other=0)
    dk = tl.zeros((BLOCK, D), tl.float32)
    dv = tl.zeros((BLOCK, D), tl.float32)
    for start in range(0, N, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        offsets = bh * N * D + rows[:, None] * D + ds[None, :]
        q = tl.load(Q + offsets, mask=rows[:, None] < N, other=0)
        do = tl.load(DO + offsets, mask=rows[:, None] < N, other=0)
        lse = tl.load(LSE + bh * N + rows, mask=rows < N, other=0)
        delta = tl.load(DELTA + bh * N + rows, mask=rows < N, other=0)
        s = tl.dot(q, kt, input_precision='ieee') * SCALE
        valid = (rows[:, None] < N) & (cols[None, :] < N)
        if CAUSAL:
            valid = valid & (cols[None, :] <= rows[:, None])
        p = tl.exp(tl.where(valid, s - lse[:, None], -float('inf')))
        dp = tl.dot(do, vt, input_precision='ieee')
        dscores = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(dscores).to(q.dtype), q, input_precision='ieee') * SCALE
        dv += tl.dot(tl.trans(p).to(do.dtype), do, input_precision='ieee')
    offsets = bh * N * D + cols[:, None] * D + ds[None, :]
    tl.store(DK + offsets, dk, mask=cols[:, None] < N)
    tl.store(DV + offsets, dv, mask=cols[:, None] < N)


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal):
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError('Expected equal [B, H, N, D] shapes')
        if q.numel() == 0 or q.shape[-1] not in (16, 32, 64, 128):
            raise ValueError('Nonempty input and D in {16, 32, 64, 128} required')
        if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
            raise ValueError('Inputs must share device and dtype')
        if q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError('Expected FP32, FP16 or BF16')
        if not all(x.is_contiguous() for x in (q, k, v)):
            raise ValueError('Inputs must be contiguous')
        if not q.is_cuda and os.environ.get('TRITON_INTERPRET') != '1':
            raise ValueError('CUDA required; CPU is only for Triton interpreter diagnostics')
        b, h, n, d = q.shape
        scale = d ** -0.5
        out = torch.empty_like(q)
        lse = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(n, 32), b * h)
        _forward[grid](q, k, v, out, lse, n, d, scale, causal, 32)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        q, k, v, out, lse = ctx.saved_tensors
        do = do.contiguous()
        b, h, n, d = q.shape
        delta = torch.empty_like(lse)
        dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
        grid = (triton.cdiv(n, 32), b * h)
        _delta[grid](out, do, delta, n, d, 32)
        _backward_dq[grid](q, k, v, do, lse, delta, dq, n, d, ctx.scale, ctx.causal, 32)
        _backward_dkdv[grid](q, k, v, do, lse, delta, dk, dv, n, d, ctx.scale, ctx.causal, 32)
        return dq, dk, dv, None


def flash_attention(q, k, v, causal=False):
    return _FlashAttention.apply(q, k, v, causal)


def check(device):
    """Compare outputs and vector-Jacobian products against FP32 torch reference."""
    torch.manual_seed(42)
    # Include ragged sequence lengths, multiple heads/batches, and causal masking.
    for b, h, n, d in [(1, 1, 17, 16), (1, 2, 65, 32), (2, 2, 33, 64), (1, 1, 31, 128)]:
        for causal in (False, True):
            inputs = [torch.randn(b, h, n, d, device=device, requires_grad=True) for _ in range(3)]
            q, k, v = inputs
            upstream = torch.randn_like(q)
            scores = q @ k.transpose(-1, -2) / d ** 0.5
            if causal:
                mask = torch.ones(n, n, device=device, dtype=torch.bool).triu(1)
                scores = scores.masked_fill(mask, -float('inf'))
            reference = scores.softmax(dim=-1) @ v
            expected = torch.autograd.grad(reference, inputs, upstream)
            actual = flash_attention(q, k, v, causal)
            gradients = torch.autograd.grad(actual, inputs, upstream)
            torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-4)
            for got, want in zip(gradients, expected):
                torch.testing.assert_close(got, want, atol=3e-4, rtol=3e-4)
            print(f'PASS shape={(b, h, n, d)} causal={causal}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.check:
        check(args.device)
    else:
        parser.print_help()
