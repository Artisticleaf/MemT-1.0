"""Store a TP-independent memory snapshot and restore each rank's local heads."""

from types import SimpleNamespace

from safetensors import safe_open
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from sglang.srt.runtime_context import get_parallel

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
                overwrite=envelope.get("overwrite", False),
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
        with safe_open(
            snapshot_path(opts["directory"], envelope["file"]), framework="pt"
        ) as f:
            if f.metadata() != {
                "identity": opts["identity"],
                "format": SNAPSHOT_FORMAT,
            }:
                raise ValueError("Snapshot belongs to a different model")
            has = bool(f.keys())
            for layer, storage in self.sessions.pool.storage.items():
                if has:
                    heads = storage.shape[2]
                    start = ps.attn_tp_rank * heads
                    storage[slot].copy_(
                        f.get_slice(f"memory.{layer}")[:, start : start + heads]
                    )
                else:
                    storage[slot].zero_()
        self.sessions.transaction(
            envelope["session"], envelope["transaction"]
        ).has_memory = has
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has,
        }
