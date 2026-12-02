"""Stock GLM KDA/MLA/MoE serving with MemT before each MLA output projection."""

import json
import os
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from sglang.srt.distributed import tensor_model_parallel_all_gather
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration as NativeGLM
from sglang.srt.runtime_context import get_exec, get_parallel

from memt_sglang.runtime.hooks import install_sglang_hooks

from .memory import MemoryBlock

install_sglang_hooks(version="1.0.0")


class Glm5NextForConditionalGeneration(NativeGLM):
    @torch.no_grad()
    def load_weights(self, weights, is_nextn=False):
        result = super().load_weights(weights, is_nextn=is_nextn)
        if get_exec().comm.disable_custom_all_reduce:
            # The native LM head also allocates symmetric memory on first use.
            self.logits_processor._logits_gatherer = tensor_model_parallel_all_gather
        folder = Path(os.environ["GLM_MEMT_ADAPTER"])
        config = json.loads((folder / "memory.json").read_text())
        self.memt_state_shapes = {}
        self.pending_read = None
        self.graph_slots = None
        self.in_memory_capture = False
        ps = get_parallel()
        text = getattr(self.config, "text_config", self.config)
        local_layers = self.model.layers
        with safe_open(folder / "memory.safetensors", framework="pt") as reader:
            for key in reader.keys():
                if key.endswith(".router_bias"):
                    bias = local_layers[
                        int(key.split(".")[0])
                    ].mlp.gate.e_score_correction_bias
                    bias.copy_(reader.get_tensor(key))
            for index in config["layers"]:
                attn = local_layers[index].self_attn
                prefix = f"{index}.memt."
                tensors = {
                    k[len(prefix) :]: reader.get_tensor(k)
                    for k in reader.keys()
                    if k.startswith(prefix)
                }
                block = MemoryBlock(
                    tensors,
                    config,
                    text,
                    ps.attn_tp_rank,
                    ps.attn_tp_size,
                    attn.o_proj.weight.device,
                    reference=os.getenv("GLM_MEMT_REFERENCE") == "1",
                )
                attn.add_module("memt", block)
                self.memt_state_shapes[index] = (
                    1,
                    block.num_heads,
                    block.head_dim,
                    block.head_dim,
                )
                attn.register_forward_pre_hook(
                    partial(self._prepare, index), with_kwargs=True
                )
                attn.o_proj.register_forward_pre_hook(self._inject)
        return result

    def _prepare(self, index, attn, args, kwargs):
        runtime = getattr(self, "memt_runtime", None)
        if runtime is None:
            return
        hidden = kwargs["hidden_states"]
        if self.in_memory_capture:
            slots = self.graph_slots[: len(hidden)]
            self.pending_read, _ = attn.memt.packed_query_slots(
                hidden,
                runtime.pool.storage[index][:, 0],
                slots,
                lengths=(1,) * len(hidden),
            )
        else:
            self.pending_read = hidden.new_empty(len(hidden), attn.memt.value_dim)
            self._prefill_memory(index, attn.memt, hidden, self.pending_read)

    @eager_on_graph
    def _prefill_memory(self, index, block, hidden, out):
        # The transformer graph owns hidden and the bridge. Transactions, slot
        # ownership and the live token spans are resolved on every replay.
        runtime = self.memt_runtime
        if runtime.plan and runtime.plan.samples:
            runtime.run_layer(index, hidden, out, block)
        else:
            out.zero_()

    def _inject(self, proj, args):
        residual = self.pending_read
        self.pending_read = None
        if residual is not None:
            return (args[0] + residual, *args[1:])

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        runtime = getattr(self, "memt_runtime", None)
        if runtime is None or self.in_memory_capture:
            return super().forward(input_ids, positions, forward_batch, **kwargs)
        runtime.begin(forward_batch)
        try:
            result = super().forward(input_ids, positions, forward_batch, **kwargs)
        except BaseException:
            self.pending_read = None
            runtime.finish(False)
            raise
        runtime.finish(True)
        return result


EntryClass = Glm5NextForConditionalGeneration
