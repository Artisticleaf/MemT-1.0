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
