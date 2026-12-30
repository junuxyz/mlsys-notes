# Benchmarking Qwen3.5 Inference on Ironwood TPUs with vLLM

Ran Qwen3.5-35B-A3B-FP8 on one Ironwood host with four chips (v7x-8).

## Environment

- vLLM 0.34.0
- [vllm-torchtpu at `10e18cc454`](https://github.com/vllm-project/vllm-torchtpu/tree/10e18cc454c121c8a3f1558391a458984d3fc34e)
- libtpu 0.0.50

## Setup

On the TPU worker, [install vllm-torchtpu from source](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/docs/getting_started/installation.md#L106-L126) with `uv`.

```bash
repo=~/vllm-torchtpu
git clone https://github.com/vllm-project/vllm-torchtpu.git "$repo"
git -C "$repo" checkout 10e18cc454c121c8a3f1558391a458984d3fc34e
VLLM_TARGET_DEVICE=empty uv sync --directory "$repo" --python 3.12 --group vllm
```

Activate the environment in both terminals.

```bash
source ~/vllm-torchtpu/.venv/bin/activate
```

## Run one benchmark

Run these commands from this directory in a vLLM TorchTPU environment on the allocated worker.

| Experiment | Terminal 1 | Terminal 2, after the server is ready |
| --- | --- | --- |
| 8K1K at C1 | `./serve_cmd.sh` | `./bench_cmd.sh` |

## Reproduce the concurrency sweep

Stop the previous server first. The sweep starts its own server with `--max-num-seqs 512` and reuses it for all 30 runs.

```bash
./bench_cmd.sh sweep --dry-run
./bench_cmd.sh sweep
```

Each sweep writes to a new `results/ironwood-YYYYMMDD-HHMMSS/` directory.

For each workload, the client runs once at every concurrency limit, using seed 42 and an unlimited request rate.

| Concurrency | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompts | 32 | 32 | 32 | 32 | 64 | 128 | 256 | 512 | 1,024 | 1,024 |

To customize the sweep, edit `WORKLOADS`, `CONCURRENCIES` or `MIN_RATIO` in [generate_clients.py](generate_clients.py). Run `python3 generate_clients.py > clients.json` to regenerate the file. The [recorded settings](results/ironwood-sweep/clients.json) remain available for comparison.

## Additional Resources

- [Full startup log](results/startup-max-seqs-128.log) (`--max-num-seqs 128`, all 8 workers, identifying details masked)
- [Sweep startup log](results/ironwood-sweep/result.log#L1-L38) (`--max-num-seqs 512`)
- [Benchmark log](results/ironwood-sweep/result.log) (all 30 runs)
- [Raw benchmark results](results/ironwood-sweep/) (JSON per run)
- [Results summary](results/ironwood-sweep/summary.csv) (CSV)
- [Sweep command](results/ironwood-sweep/command.txt) and [client configurations](results/ironwood-sweep/clients.json)
