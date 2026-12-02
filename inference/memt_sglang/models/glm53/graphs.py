"""Populate graph-owned slot indices once per decode step."""

from functools import wraps

import torch


def install_graph():
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner as Runner,
    )
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

    prefill_load = PrefillCudaGraphRunner.load_batch

    @wraps(prefill_load)
    def load_prefill(runner, batch, *args, **kwargs):
        result = prefill_load(runner, batch, *args, **kwargs)
        static, _ = result
        static.rids = batch.rids
        static.global_num_token_non_padded_cpu = sum(batch.extend_seq_lens_cpu)
        return result

    PrefillCudaGraphRunner.load_batch = load_prefill
    capture, load = Runner.capture_one_shape, Runner.load_batch

    @wraps(capture)
    def capture_memory(runner, *args, **kwargs):
        model = runner.model_runner.model
        if model.graph_slots is None:
            device = next(model.parameters()).device
            model.graph_slots = torch.full(
                (runner.max_bs,), -1, device=device, dtype=torch.int64
            )
        model.in_memory_capture = True
        try:
            return capture(runner, *args, **kwargs)
        finally:
            model.in_memory_capture = False

    @wraps(load)
    def load_slots(runner, forward_batch, *args, **kwargs):
        result = load(runner, forward_batch, *args, **kwargs)
        model = runner.model_runner.model
        sessions = model.memt_runtime.worker_sessions
        slots = []
        for rid in forward_batch.rids or ():
            record = sessions.requests.get(rid)
            slots.append(
                record.slot
                if record
                and not record.complete
                and sessions.memory_read[record.request.session]
                else -1
            )
        values = tuple(slots)
        if values != getattr(model, "_previous_slots", None):
            buffer = model.graph_slots
            ids = torch.tensor(
                slots + [-1] * (len(buffer) - len(slots)),
                dtype=torch.int64,
                pin_memory=True,
            )
            buffer.copy_(ids, non_blocking=True)
            model._previous_slots = values
        return result

    Runner.capture_one_shape = capture_memory
    Runner.load_batch = load_slots


def install_snapshots():
    from types import SimpleNamespace

    from sglang.srt.runtime_context import get_parallel

    from memt_sglang.runtime import control
    from memt_sglang.runtime.snapshots import save_snapshot

    def export(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=False)
        tx = envelope.get("transaction")
        has = (
            self.sessions.transaction(envelope["session"], tx).has_memory
            if tx
            else self.sessions.has_memory[envelope["session"]]
        )
        pool = self.sessions.pool
        ps = get_parallel()
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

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
            "format": control.SNAPSHOT_FORMAT,
            "has_memory": has,
        }

    def restore(self, envelope):
        from safetensors import safe_open

        from memt_sglang.runtime.snapshots import snapshot_path

        slot = self._snapshot_slot(envelope, require_transaction=True)
        opts = self._snapshot_options(envelope)
        ps = get_parallel()
        with safe_open(
            snapshot_path(opts["directory"], envelope["file"]), framework="pt"
        ) as f:
            if f.metadata() != {
                "identity": opts["identity"],
                "format": control.SNAPSHOT_FORMAT,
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
            "format": control.SNAPSHOT_FORMAT,
            "has_memory": has,
        }

    control.WorkerControl._export = export
    control.WorkerControl._import = restore
