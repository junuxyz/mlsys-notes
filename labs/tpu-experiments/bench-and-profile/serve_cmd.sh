#!/usr/bin/env bash
model=Qwen/Qwen3.5-35B-A3B-FP8
serve_cmd=(
    vllm serve "$model" --host 127.0.0.1
    --tensor-parallel-size 8 --enable-expert-parallel
    --kv-cache-dtype fp8 --attention-backend CUSTOM
    --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs "${MAX_NUM_SEQS:-512}"
    --gpu-memory-utilization 0.9 --no-enable-prefix-caching --block-size 256
    --limit-mm-per-prompt '{"image":0,"video":0}'
    --default-chat-template-kwargs '{"enable_thinking":false}'
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    exec "${serve_cmd[@]}" "$@"
fi
