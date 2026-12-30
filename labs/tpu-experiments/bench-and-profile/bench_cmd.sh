#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/serve_cmd.sh" || exit 1
bench_cmd=(
    vllm bench serve --backend vllm --base-url http://127.0.0.1:8000
    --model "$model" --dataset-name random
    --ignore-eos --temperature 0 --seed 42 --request-rate inf
    --metric-percentiles 50,90,99
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    clients="$(dirname "$0")/clients.json"
    if [[ "${1:-}" == sweep ]]; then
        shift
        # vLLM splits each base command with shlex.split, including the JSON flags.
        join_cmd() { python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "$@"; }
        server=$(join_cmd "${serve_cmd[@]}")
        client=$(join_cmd "${bench_cmd[@]}")
        exec vllm bench sweep serve --serve-cmd "$server" --bench-cmd "$client" \
            --bench-params "$clients" --num-runs 1 --server-ready-timeout 3600 \
            --output-dir ./results --experiment-name "ironwood-$(date +%Y%m%d-%H%M%S)" \
            --show-stdout "$@"
    fi

    # Select the 8K1K, C1 example independently of the sweep order.
    params=$(cd "$(dirname "$0")" && python3 -B - <<'PY'
import json
import sys
from pathlib import Path

from generate_clients import make_run

example = make_run(8192, 1024, 1)
keys = ("random_input_len", "random_output_len", "max_concurrency")
for run in json.loads(Path("clients.json").read_text()):
    if all(run[k] == example[k] for k in keys):
        break
else:
    sys.exit("No 8K1K C1 example found in clients.json")
for key, value in run.items():
    print("--" + key.replace("_", "-"))
    print(value)
PY
)
    args=()
    while IFS= read -r arg; do args+=("$arg"); done <<< "$params"
    exec "${bench_cmd[@]}" "${args[@]}" --percentile-metrics ttft,tpot,itl,e2el "$@"
fi
