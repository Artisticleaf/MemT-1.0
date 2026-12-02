"""Launch the native SGLang GLM engine with MemT session control."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def scheduler(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process

    from memt_sglang.runtime.hooks import install_scheduler_hooks

    from .graphs import install_graph
    from .snapshots import ShardedHeadControl

    install_graph()
    install_scheduler_hooks(version="1.0.0", control_class=ShardedHeadControl)
    return run_scheduler_process(*args, **kwargs)


def tokenizer(*args, **kwargs):
    from sglang.srt.entrypoints.http_server import init_tokenizer_manager

    from memt_sglang.runtime.hooks import install_tokenizer_control

    result = init_tokenizer_manager(*args, **kwargs)
    install_tokenizer_control(result[0])
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--max-sessions-per-rank", dest="sessions", type=int, default=32
    )
    parser.add_argument(
        "--max-inflight-commits-per-rank", dest="commits", type=int, default=4
    )
    parser.add_argument("--state-directory", type=Path, required=True)
    opts, native = parser.parse_known_args()
    adapter = opts.adapter.resolve()
    raw = (adapter / "memory.json").read_bytes()
    cfg = json.loads(raw)
    runtime = dict(
        max_sessions_per_rank=opts.sessions,
        max_inflight_commits_per_rank=opts.commits,
        min_kv_tokens=1,
    )
    identity = hashlib.sha256(raw).hexdigest()
    os.environ.update(
        GLM_MEMT_ADAPTER=str(adapter),
        SGLANG_EXTERNAL_MODEL_PACKAGE="memt_sglang.models.glm53",
        MEMT_STATE_DIRECTORY=str(opts.state_directory.resolve()),
        MEMT_HF_SNAPSHOT_IDENTITY=identity,
        MEMT_MODEL_IDENTITY=identity,
        MEMT_MEMORY_ENCODING="glm53-text-v1",
    )
    os.environ.setdefault("MEMT_EXPERIMENT_SLOT_READ", "1")
    if os.getenv("GLM_MEMT_REFERENCE") != "1":
        os.environ.setdefault("MEMT_EXPERIMENT_COMMIT_PLAN_CACHE", "1")
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.entrypoints import http_server
    from sglang.srt.server_args import prepare_server_args

    from memt_sglang.runtime.http import install_http

    args = prepare_server_args(
        [
            "--model-path",
            cfg["backbone"],
            "--json-model-override-args",
            json.dumps({"memt_runtime": runtime}),
            *native,
        ]
    )
    args.resolve_once()
    resolved = resolving_view(args)
    service = dict(
        model="glm53flash-memt",
        memt_runtime=runtime,
        chunk_tokens=cfg["chunk_tokens"],
        max_prefill_tokens=resolved.max_prefill_tokens,
        snapshot_identity=identity,
        memory_encoding="glm53-text-v1",
    )

    if resolved.speculative_algorithm:
        raise ValueError(
            "This adapter captures one memory read per decode row; speculative verification requires a separate slot layout."
        )
    if resolved.pp_size != 1 or getattr(resolved, "attn_dp_size", 1) != 1:
        raise ValueError(
            "GLM MemT supports tensor parallelism and replica data parallelism"
        )
    install_http(http_server, service, dp_size=resolved.dp_size)
    http_server.launch_server(
        args,
        init_tokenizer_manager_func=tokenizer,
        run_scheduler_process_func=scheduler,
    )


if __name__ == "__main__":
    main()
