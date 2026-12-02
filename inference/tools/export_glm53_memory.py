"""Export a GLM MemT DCP iteration, including its persistent MoE router biases."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file


def export(checkpoint, backbone, destination, chunk_tokens, output_gate_softcap_limit):
    tracker = checkpoint / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        checkpoint = checkpoint / f"iter_{int(tracker.read_text()):07d}"
    backbone_config = json.loads((backbone / "config.json").read_text())
    text_config = backbone_config["text_config"]
    layer_types = text_config["layer_types"]
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata().state_dict_metadata
    tensors = {
        k: torch.empty(v.size, dtype=v.properties.dtype)
        for k, v in metadata.items()
        if k.startswith("decoder.layers.")
        and (".core_attention.memory." in k or k.endswith(".mlp.router.expert_bias"))
    }
    dcp.load(tensors, storage_reader=reader, no_dist=True)
    converted = {}
    layers = set()
    for name, tensor in tensors.items():
        _, _, physical, _, branch, suffix = name.split(".", 5)
        layer = (
            int(physical) // 2
        )  # Megatron uses alternating attention and MLP layers.
        if branch == "self_attention" and suffix.startswith("core_attention.memory."):
            layers.add(layer)
            converted[
                f"{layer}.memt.{suffix.removeprefix('core_attention.memory.')}"
            ] = tensor
        elif branch == "mlp" and suffix == "router.expert_bias":
            converted[f"{layer}.router_bias"] = tensor
        else:
            raise ValueError(f"Unmapped model tensor: {name}")
    if sorted(layers) != [
        i for i, kind in enumerate(layer_types) if kind == "deepseek_sparse_attention"
    ]:
        raise ValueError(
            f"Memory layers differ from the backbone MLA layers: {sorted(layers)}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    save_file(converted, destination / "memory.safetensors")
    with (destination / "memory.safetensors").open("rb") as weights:
        weights_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
    config = dict(
        layers=sorted(layers),
        num_memory_heads=text_config["num_attention_heads"],
        chunk_tokens=chunk_tokens,
        output_gate_softcap_limit=output_gate_softcap_limit,
        weights_sha256=weights_sha256,
        checkpoint=checkpoint.name,
        backbone=str(backbone.resolve()),
    )
    (destination / "memory.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        checkpoint.name,
        len(layers),
        "memory layers,",
        len(converted),
        "tensors",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "backbone", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--output-gate-softcap-limit", type=float, default=2.0)
    args = parser.parse_args()
    export(**vars(args))
