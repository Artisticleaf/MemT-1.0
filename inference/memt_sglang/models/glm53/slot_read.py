"""Read TP-local FP32 state directly, avoiding a gathered copy per decode step."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh


@triton.jit
def _read(
    q,
    pool,
    slots,
    out,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
    KD: tl.constexpr,
):
    row, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + row)
    k = tl.arange(0, KD)
    v = tile * TILE + tl.arange(0, TILE)
    query = tl.load(q + (row * H + h) * D + k, k < D, 0).to(tl.float32)
    state = tl.load(
        pool + ((slot * H + h) * D + k[:, None]) * D + v[None, :],
        (slot >= 0) & (k[:, None] < D) & (v[None, :] < D),
        0,
    )
    state = state.to(tl.bfloat16).to(tl.float32)
    value = tl.sum(state * query[:, None], axis=0) * SCALE
    tl.store(out + (row * H + h) * D + v, value, v < D)


def decode_read(q, pool, slots, scale):
    _, rows, heads, dim = q.shape
    out = torch.empty_like(q)
    _read[(rows, heads, triton.cdiv(dim, 32))](
        q.contiguous(),
        pool,
        slots,
        out,
        heads,
        dim,
        scale,
        32,
        triton.next_power_of_2(dim),
    )
    return out


@triton.jit
def _norm_gate(
    read,
    gate,
    gain,
    out,
    D: tl.constexpr,
    BD: tl.constexpr,
    EPS: tl.constexpr,
    LIMIT: tl.constexpr,
):
    # The training block rounds the normalized activation to BF16 *before* gain.
    row = tl.program_id(0)
    x = tl.arange(0, BD)
    offsets = row * D + x
    r = tl.load(read + offsets, x < D, 0).to(tl.float32)
    g = tl.load(gate + offsets, x < D, 0).to(tl.float32)
    w = tl.load(gain + x, x < D, 0)
    r = (r * tl.rsqrt(tl.sum(r * r, 0) / D + EPS)).to(tl.bfloat16)
    r = (r * w).to(tl.bfloat16)
    g = g * tl.sigmoid(g)
    g = LIMIT * tanh(g / LIMIT)
    tl.store(out + offsets, r.to(tl.float32) * g, x < D)


def norm_gate(read, gate, gain, eps, limit):
    dim = read.shape[-1]
    out = torch.empty_like(read, memory_format=torch.contiguous_format)
    _norm_gate[(read.numel() // dim,)](
        read.contiguous(),
        gate.contiguous(),
        gain,
        out,
        dim,
        triton.next_power_of_2(dim),
        eps,
        limit,
    )
    return out
