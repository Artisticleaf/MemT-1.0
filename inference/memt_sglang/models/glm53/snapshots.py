"""Store a TP-independent memory snapshot and restore each rank's local heads."""

from types import SimpleNamespace

import torch
from safetensors import SafetensorError, safe_open
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from sglang.srt.runtime_context import get_parallel

from memt_sglang.protocol import validate_boolean
from memt_sglang.runtime.control import WorkerControl
from memt_sglang.runtime.snapshots import SNAPSHOT_FORMAT, save_snapshot, snapshot_path


class ShardedHeadControl(WorkerControl):
    def _export(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=False)
        tx = envelope.get("transaction")
        has = (
            self.sessions.transaction(envelope["session"], tx).has_memory
            if tx
            else self.sessions.has_memory[envelope["session"]]
        )
        pool = self.sessions.pool
        ps = get_parallel()

        group = get_attn_tp_group()
        storage = {}
        if has:
            for layer, tensor in pool.storage.items():
                part = tensor[slot, 0].contiguous()
                full = group.all_gather(part, dim=0)
                if ps.attn_tp_rank == 0:
                    storage[layer] = full[None, None]
        if ps.attn_tp_rank == 0:
            return save_snapshot(
                SimpleNamespace(storage=storage),
                0,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                has_memory=has,
                **self._snapshot_options(envelope),
            )
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has,
        }

    def _import(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=True)
        opts = self._snapshot_options(envelope)
        ps = get_parallel()
        pool = self.sessions.pool.storage
        try:
            with safe_open(
                snapshot_path(opts["directory"], envelope["file"]), framework="pt"
            ) as f:
                if f.metadata() != {
                    "identity": opts["identity"],
                    "format": SNAPSHOT_FORMAT,
                }:
                    raise ValueError("Snapshot model/encoding/format identity mismatch")
                has = bool(f.keys())
                if has and set(f.keys()) != {f"memory.{layer}" for layer in pool}:
                    raise ValueError("Snapshot memory layer set mismatch")
                for layer, storage in pool.items():
                    if not has:
                        storage[slot].zero_()
                        continue
                    one, heads, key_dim, value_dim = storage.shape[1:]
                    src = f.get_slice(f"memory.{layer}")
                    if src.get_shape() != [
                        one,
                        heads * ps.attn_tp_size,
                        key_dim,
                        value_dim,
                    ]:
                        raise ValueError(f"Snapshot shape mismatch on layer {layer}")
                    first = ps.attn_tp_rank * heads
                    local = src[:, first : first + heads]
                    if local.dtype != torch.float32 or not torch.isfinite(local).all():
                        raise ValueError(
                            f"Expected finite FP32 memory on layer {layer}"
                        )
                    storage[slot].copy_(local)
        except SafetensorError as error:
            raise ValueError("Invalid memory snapshot") from error
        self.sessions.transaction(
            envelope["session"], envelope["transaction"]
        ).has_memory = has
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has,
        }
