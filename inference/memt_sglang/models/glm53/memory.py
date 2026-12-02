"""Grouped GLM MemT projections and TP-local snapshot state."""

import torch
import torch.nn.functional as F
from torch import nn

from memt_sglang.models.deepseek.ops.packed import (
    packed_write_state,
    token_memory_packed,
)
from memt_sglang.models.deepseek.ops.read import packed_snapshot_read

from .projections import gate_operands, latent_norm, unit_norm


def norm(x, weight, eps):
    work = x.float()
    return (work * torch.rsqrt(work.square().mean(-1, keepdim=True) + eps)).to(
        x.dtype
    ) * weight


def unit(x):
    work = x.float()
    return (work * torch.rsqrt(work.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def expand(latent, weight):
    if weight.size(0) == 1:
        return F.linear(latent.flatten(1), weight[0])
    return torch.einsum("tgr,gdr->tgd", latent, weight).flatten(1)


class MemoryBlock(nn.Module):
    def __init__(self, tensors, config, text, rank, world, device, *, reference=False):
        super().__init__()
        groups, width, kv = tensors["k_group_up"].shape
        heads = config["num_memory_heads"]
        self.num_heads = heads // world
        self.head_dim = text.v_head_dim
        self.value_dim = self.num_heads * self.head_dim
        self.chunk_tokens = config["chunk_tokens"]
        self.scale = self.head_dim**-0.5
        self.eps = text.rms_norm_eps
        self.softcap = config["output_gate_softcap_limit"]
        self.reference = reference
        start, stop = rank * self.value_dim, (rank + 1) * self.value_dim
        first, last = start // width, (stop - 1) // width
        self.groups = last - first + 1
        # Native TP divides heads; group boundaries can also fall inside a TP shard.
        group_slice = slice(first, last + 1)
        crop = slice(start - first * width, stop - first * width)
        self.crop = crop
        qrank = tensors["q_norm.weight"].numel()
        gate_keys = ("b_group_up", "w_group_up", "f_group_up", "g_group_up")
        ranks = [kv, kv, *(tensors[k].size(-1) for k in gate_keys)]
        self.rows = [qrank, *(self.groups * r for r in ranks)]
        source = tensors["in_proj.weight"].split([qrank, *(groups * r for r in ranks)])
        rows = [
            source[0],
            *(
                part.unflatten(0, (groups, r))[group_slice].flatten(0, 1)
                for part, r in zip(source[1:], ranks)
            ),
        ]
        weights = {
            "input_weight": torch.cat(rows),
            "query_weight": torch.cat((rows[0], rows[-1])),
            "qnorm": tensors["q_norm.weight"],
            "onorm": tensors["o_norm.weight"],
            "qup": tensors["q_up.weight"][start:stop],
            "bias": tensors["g_bias"][start:stop],
            "dbias": tensors["decay_bias"][start:stop],
            "dscale": tensors["decay_scale_log"][
                rank * self.num_heads : (rank + 1) * self.num_heads
            ],
        }
        for name in ("k_group_norm", "v_group_norm"):
            weights[name] = tensors[name].reshape(groups, kv)[group_slice]
        for name in ("k_group_up", "v_group_up", *gate_keys):
            weights[name] = tensors[name][group_slice]
        for name, value in weights.items():
            self.register_buffer(
                name, value.contiguous().to(device=device, dtype=torch.bfloat16)
            )

        self.register_buffer("decay_scale", -self.dscale.float().exp())

    def grouped(self, x, weight):
        return expand(x.unflatten(-1, (self.groups, -1)), weight)[:, self.crop]

    def writer(self, k, v, b, w, f, shape):
        norm_fn = norm if self.reference else latent_norm
        k = norm_fn(k.unflatten(-1, (self.groups, -1)), self.k_group_norm, self.eps)
        v = norm_fn(v.unflatten(-1, (self.groups, -1)), self.v_group_norm, self.eps)
        k = expand(k, self.k_group_up)[:, self.crop].reshape(shape)
        k = unit(k) if self.reference else unit_norm(k)
        v = expand(v, self.v_group_up)[:, self.crop].reshape(shape)
        b = self.grouped(b, self.b_group_up)
        w = self.grouped(w, self.w_group_up)
        f = self.grouped(f, self.f_group_up)
        if self.reference:
            erase = (0.5 * F.logsigmoid(b.float())).exp().to(k.dtype).reshape(shape)
            decay = self.decay_scale.view(1, 1, -1, 1) * F.softplus(
                f.float() + self.dbias
            ).reshape(shape)
            return k * erase, v, decay, w.sigmoid().reshape(shape)
        erased, decay, write = gate_operands(k, b, w, f, self.dbias, self.decay_scale)
        return erased, v, decay, write

    def project(self, hidden, write):
        if write or self.reference:
            q, k, v, b, w, f, gate = F.linear(hidden, self.input_weight).split(
                self.rows, -1
            )
        else:
            q, gate = F.linear(hidden, self.query_weight).split(
                (self.rows[0], self.rows[-1]), -1
            )
        shape = (1, len(hidden), self.num_heads, self.head_dim)
        norm_fn = norm if self.reference else latent_norm
        q = F.linear(norm_fn(q, self.qnorm, self.eps), self.qup).reshape(shape)
        q = unit(q) if self.reference else unit_norm(q)
        gate = (self.grouped(gate, self.g_group_up) + self.bias).reshape(shape)
        operands = (
            self.writer(k, v, b, w, f, shape) if write or self.reference else None
        )
        return q, gate, operands

    def write_from_empty(self, hidden, state, lengths):
        # A newly allocated or reset state has an identically zero readout.
        # Skip Q, the output gate, and the state read only for that first chunk.
        weights = self.input_weight[self.rows[0] : -self.rows[-1]]
        parts = F.linear(hidden, weights).split(self.rows[1:-1], -1)
        shape = (1, len(hidden), self.num_heads, self.head_dim)
        return packed_write_state(
            *self.writer(*parts, shape), state, lengths, self.chunk_tokens
        )

    def output(self, read, gate):
        if not self.reference:
            from .slot_read import norm_gate

            return norm_gate(read, gate, self.onorm, self.eps, self.softcap).reshape(
                -1, self.value_dim
            )
        gate = self.softcap * torch.tanh(F.silu(gate.float()) / self.softcap)
        return (
            (norm(read, self.onorm, self.eps) * gate)
            .to(read.dtype)
            .reshape(-1, self.value_dim)
        )

    def packed(self, hidden, read_states, *, lengths, commit, write_states):
        q, gate, operands = self.project(hidden, commit)
        final = None
        if commit:
            read, final = token_memory_packed(
                q,
                *operands,
                read_states,
                write_states,
                lengths=lengths,
                scale=self.scale,
                chunk_tokens=self.chunk_tokens,
            )
        else:
            read = packed_snapshot_read(q, read_states, lengths, self.scale)
        return self.output(read, gate), final

    def packed_query_slots(self, hidden, pool, slots, *, lengths):
        if all(n == 1 for n in lengths) and not self.reference:
            from .slot_read import decode_read

            q, gate, _ = self.project(hidden, False)
            return self.output(decode_read(q, pool, slots, self.scale), gate), None
        from memt_sglang.models.deepseek.ops.slot_read import gather_bf16

        states = gather_bf16(pool, slots)
        return self.packed(
            hidden, states, lengths=lengths, commit=False, write_states=None
        )
