#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
    echo 'Usage: sh start_memt_glm53.sh BACKBONE_PATH ADAPTER_PATH [SGLang arguments]' >&2
    exit 2
fi
backbone=$1
adapter=$2
shift 2
exec "${MEMT_PYTHON:-python}" -m memt_sglang.models.glm53.launch \
    --model-path "$backbone" --adapter "$adapter" \
    --state-directory "${MEMT_STATE_DIRECTORY:-./memt-states}" \
    --host "${MEMT_HOST:-127.0.0.1}" --port "${MEMT_PORT:-30000}" \
    --tp-size "${TP:-2}" --dp-size "${DP:-1}" \
    --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --disable-radix-cache --disable-overlap-schedule --enable-streaming-session \
    --chunked-prefill-size -1 --max-prefill-tokens 16384 \
    --cuda-graph-backend-prefill breakable --context-length 8192 \
    "$@"
