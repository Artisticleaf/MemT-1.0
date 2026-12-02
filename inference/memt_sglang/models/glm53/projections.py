"""Fused FP32 normalization and stable GDN2 gate operands for grouped GLM memory."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import log1p


@triton.jit
def _latent_norm(
    X,
    W,
    Y,
    D: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SG: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(X + (row // G) * SX + (row % G) * SG + j, j < D, 0)
    v = x.to(tl.float32)
    square = tl.sum(v * v, 0)
    if WEIGHT:
        square = square / D
    y = (v * tl.rsqrt(square + EPS)).to(x.dtype)
    if WEIGHT:
        y = y * tl.load(W + (row % G) * D + j, j < D, 0)
    tl.store(Y + row * D + j, y, j < D)


def latent_norm(x, weight, eps):
    dim = x.shape[-1]
    groups = x.shape[-2] if x.ndim == 3 else 1
    stride_group = x.stride(-2) if groups > 1 else 0
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _latent_norm[(x.numel() // dim,)](
        x,
        weight,
        y,
        dim,
        groups,
        x.stride(0),
        stride_group,
        eps,
        True,
        triton.next_power_of_2(dim),
    )
    return y


def unit_norm(x):
    flat = x.reshape(-1, x.shape[-1])
    dim = flat.shape[1]
    y = torch.empty_like(flat, memory_format=torch.contiguous_format)
    _latent_norm[(len(flat),)](
        flat,
        flat,
        y,
        dim,
        1,
        flat.stride(0),
        0,
        1e-6,
        False,
        triton.next_power_of_2(dim),
    )
    return y.view_as(x)


@triton.jit
def _gate_operands(
    K,
    B,
    W,
    F,
    BIAS,
    SCALE,
    E,
    Y,
    L,
    WIDTH: tl.constexpr,
    D: tl.constexpr,
    SB: tl.constexpr,
    SW: tl.constexpr,
    SF: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    keep = j < WIDTH
    k = tl.load(K + row * WIDTH + j, keep, 0)
    b = tl.load(B + row * SB + j, keep, 0).to(tl.float32)
    w = tl.load(W + row * SW + j, keep, 0).to(tl.float32)
    f = tl.load(F + row * SF + j, keep, 0).to(tl.float32) + tl.load(
        BIAS + j, keep, 0
    ).to(tl.float32)
    scale = tl.load(SCALE + j // D, keep, 0)
    erase = tl.exp(-0.5 * (tl.maximum(-b, 0.0) + log1p(tl.exp(-tl.abs(b))))).to(k.dtype)
    tl.store(E + row * WIDTH + j, k * erase, keep)
    tl.store(Y + row * WIDTH + j, tl.sigmoid(w), keep)
    tl.store(
        L + row * WIDTH + j,
        scale * (tl.maximum(f, 0.0) + log1p(tl.exp(-tl.abs(f)))),
        keep,
    )


def gate_operands(key, b, w, f, bias, scale):
    shape = key.shape
    key = key.contiguous()
    width = shape[-1] * shape[-2]
    erased = torch.empty_like(key)
    write = torch.empty_like(key)
    decay = torch.empty_like(key, dtype=torch.float32)
    _gate_operands[(shape[1], triton.cdiv(width, 256))](
        key,
        b,
        w,
        f,
        bias,
        scale,
        erased,
        write,
        decay,
        width,
        shape[-1],
        b.stride(0),
        w.stride(0),
        f.stride(0),
        256,
    )
    return erased, decay, write
