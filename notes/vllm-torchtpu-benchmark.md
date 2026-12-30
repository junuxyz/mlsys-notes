# A Friendly Guide to Benchmarking LLM Inference on TPUs

<!-- figure: bench-cover flush -->

I recently got my hands on Google’s Ironwood v7x TPUs (special thanks to [Inferact and the Google TPU team](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)!) and started to explore and contribute to `vllm-torchtpu`.

I found quite a few examples of [how to get a model up and running](https://docs.vllm.ai/projects/vllm-torchtpu/en/stable/deployment/v7x_recipes/#deepseek-aideepseek-v4-flash-tp1-dp8-ep) on TPUs, but I wanted to put together a beginner-friendly, easy-to-follow guide to benchmarking LLM inference from scratch.

We’ll go through the entire process together, from serving [Qwen3.5-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) and choosing workloads to running benchmark sweeps and interpreting the results. I’ve also included the [startup log](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log) and [benchmark results](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/summary.csv) so you can follow along even if you don’t have access to TPUs.

## Model serving on Ironwood

Before running the benchmarks, we first need to load the model.

```bash
vllm serve "Qwen/Qwen3.5-35B-A3B-FP8" \
    --host 127.0.0.1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --kv-cache-dtype fp8 \
    --attention-backend CUSTOM \
    --max-model-len 16384 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.9 \
    --no-enable-prefix-caching \
    --block-size 256 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --default-chat-template-kwargs '{"enable_thinking":false}'
```

You can select a flag in the command above to see what it refers to. Below, we will go over them in a bit more detail.

```bash
--tensor-parallel-size 8 \
--enable-expert-parallel \
```

Each Ironwood chip contains two smaller pieces of silicon called *[chiplets](https://docs.cloud.google.com/tpu/docs/tpu7x#dual-chiplet_architecture)*. Even though they’re part of the same physical chip, frameworks such as TorchTPU and `vllm-torchtpu` see each one as a **separate device**. So with $n$ physical chips, we can shard the model weights and KV cache across $2n$ devices. Throughout this post, we’ll use a single Ironwood host with four physical chips, which is recognized as 8 devices (also written as `v7x-8`).

<!-- figure: tpu-devices flush -->

The current setup is a typical `DP1TP8EP8` setup, where we have one replica of the model, with its weights and KV cache sharded across eight devices. With expert parallelism enabled, we also split the model’s routed experts across those same eight devices.

```bash
--kv-cache-dtype fp8 \
```

Each KV element takes up one byte in [FP8](https://handbook.modular.com/inference-optimization/kv-cache-compression/#fp8-kv-cache) instead of two bytes in BF16. By doing this, we can fit more tokens in the same amount of memory. However, I ended up missing out on the memory savings in this experiment due to some padding in the TPU KV cache layout. Long story short, I forgot to set an environment variable (`VLLM_KV_CACHE_LAYOUT=HND`) that would have avoided this padding. Hopefully, [this PR](https://github.com/vllm-project/vllm-torchtpu/pull/4397) gets merged soon so we won’t have to set it manually!

```bash
--attention-backend CUSTOM \
```

By setting `attention-backend` to `CUSTOM`, `vllm-torchtpu` selects [Batched Ragged Paged Attention (RPA)](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/src/vllm_torchtpu/platforms/tpu_platform.py#L1339-L1351). If we leave this flag out when running `vllm serve` directly, Qwen3.5 uses regular RPA.

```bash
--block-size 256 \
```

We initially set the block size to 256. We’ll see [how the block size actually changes](#inspecting-the-startup-log) during engine initialization in a bit.

```bash
--max-model-len 16384 \
--max-num-batched-tokens 8192 \
--max-num-seqs 128 \
```

These are the three parameters vLLM uses to limit how long a request can be and how much work the scheduler can put into a single step. At each *step*, the scheduler picks a group of tokens (batch) to process together.

These parameters can affect both latency and throughput pretty substantially. Generally speaking, increasing `--max-num-batched-tokens` and `--max-num-seqs` lets vLLM process more work per step. This can improve throughput at the cost of higher latency per request.

How do we set these values?

The vLLM docs do provide hardware-specific defaults in recipes, but there isn't a single optimal configuration for every workload. A reasonable starting point is to follow the recommended serving recipe for the model and tune the parameters (following the [tuning guidelines](https://docs.vllm.ai/en/v0.34.0/configuration/optimization/)) based on the results you get. Since our goal isn't reaching the most performant parameter setup, we’ll use a budget of 8,192 tokens per step and keep the 128 sequence limit addressed in [Qwen3.5 recipe for TPU v7x](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/scripts/vllm/benchmarking/configs/qwen3.5-35b-fp8-tp8-ep.sh).

```bash
--no-enable-prefix-caching \
```

For realistic serving scenarios with workloads that share prefixes such as [agentic workloads](https://inferencex.semianalysis.com/blog/agentx-inferencexv3-does-cuda-moat), we would enable prefix caching. However, when we use random synthetic data, we often disable it to see the raw performance of an engine.

```bash
--limit-mm-per-prompt '{"image":0,"video":0}' \
```

Qwen3.5 is a multimodal model, so we set the image and video limits to `0` to keep this benchmark text-only.

Finally, it’s worth noting that we’re using an *[aggregated](https://docs.redhat.com/ko/documentation/red_hat_ai_inference/3.6/discover-llmd_disaggregated_vs_aggregated_serving)* setup - the same engine handles both prefill (processing the prompt) and decode (generating subsequent tokens) - so prefill and decode can run together in the same step.

### Inspecting the startup log

> [!NOTE]
> This section is for people who are interested in how the `vllm-torchtpu` runtime works under the hood when we run `vllm serve` and the engine starts up. If you only want to see how to benchmark and profile things, feel free to [skip this part](#example-8k1k-at-c1)!

What happens when we type `vllm serve` on an Ironwood TPU? Let’s walk through the [startup log](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log) from the command above (`--max-num-seqs 128`). Since all eight workers print many of the same messages, we’ll follow just one of them (`TP0_EP0`) alongside the API server and the engine.

<!-- timeline: Input shapes (03:16:03–03:16:49) | Load the model (03:16:49–03:16:58) | KV cache (03:16:58–03:19:54) | Compile and warm up (03:19:54–03:29:20) -->

#### 1. TPU input shapes

Source: [Startup log (line 83)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L83)

```bash
03:16:17 Using token paddings: [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
```

LLM serving is a pretty dynamic workload. As requests arrive and finish, the number of tokens we batch together can change at every step.

`vllm-torchtpu` precompiles TPU programs for a set of input shapes at startup so users don’t have to wait for compilation. When [XLA](https://openxla.org/) compiles a TPU program, it uses the input shape to plan when to move data and run each operation. However, compiling a separate program for every token count from 1 to 8,192 would take a lot of time and memory (see the logs later). So vLLM [picks just a handful of sizes](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/src/vllm_torchtpu/platforms/tpu_platform.py#L2091-L2111) to compile for, called *token buckets*.

By default, the list starts at 16 and doubles until we reach the `--max-num-batched-tokens` we set earlier (in our case, this is 8,192).

Once the server starts accepting requests, the runner [picks the smallest bucket that fits](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/src/vllm_torchtpu/runner/tpu_runner.py#L11370-L11382) at each step. Say the scheduler selected 17 requests decoding one token each. We’ll use the 32 token bucket and fill the remaining 15 positions with padding. Once we’re down to 16 requests, we fit the smaller bucket exactly. Also, if there is only a single request decoding in a step, it will use the smallest 16-token bucket with 15 positions padded!

<!-- figure: tpu-step-budget flush -->

#### 2. Loading the model

Source: [Startup log (lines 827–1368)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L827-L1368)

```text
03:16:49 Loading model from scratch...
03:16:53 EP weight filter: ep_size=8, ep_rank=0, loading 32/256 experts
03:16:57 Loading weights took 3.90 seconds
```

With expert parallelism enabled, worker 0 loads 32 of the 256 routed experts while the other seven workers load their own shares.

#### 3. Memory profiling and KV-cache allocation

Source: [Startup log (lines 1480–1482)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L1480-L1482)

```text
03:16:58 Adjusting TPU FA block_size for CUSTOM: 256 -> 384, block_size_source=mamba_state_fit, supported_kernel_block_sizes=[128, 256].
03:16:58 Using KV cache block size: 384
```

We set `--block-size 256` when we ran `vllm serve`, but according to the log, it somehow got “adjusted” to **384**. So what happened?

Qwen3.5 has both full attention and Gated DeltaNet (GDN) layers. Since they share a memory pool and use slots of the same size, each slot needs to fit either a block of keys and values or a GDN state.

<details>
<summary>A more detailed explanation</summary>

Qwen3.5 has one full attention layer for every three Gated DeltaNet (GDN) layers. In this setup, vLLM’s [hybrid KV cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) manages the KV cache for full attention layers and the state for GDN layers in a shared memory pool. To let either kind of layer use any available slot, the TPU runner needs to make each layer's state the same size.

On each worker, one full attention layer stores 256 values for the key and another 256 for the value per token. Since we're using FP8 for the KV cache, that is 512 bytes per token. But again, due to the omitted `VLLM_KV_CACHE_LAYOUT=HND`, there are 512 extra bytes of padding.

Source: [Startup log (line 1478)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L1478)

```text
fa_pool_row(tokens=1, raw_payload_per_token=512 + layout_padding=512 -> physical_bytes=1024)
```

So the 256 block size we asked for takes up **256 × 1,024 bytes = 256 KiB**.

Each GDN layer updates a fixed size state as tokens arrive. If you look at `mamba_required_state_bytes` in the startup log, you’ll see that we need 278,528 bytes (**272 KiB**) to store it. Our block is just **16 KiB short**. So we need to extend it at least to 272 KiB to support both blocks.

Why is the final result 384 then? TPU runner can split a KV cache block into smaller blocks for the attention kernel. With the `CUSTOM` backend, kernel blocks can be 128 or 256 tokens each. Thus the [smallest block that fits](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/src/vllm_torchtpu/platforms/tpu_block_size_utils.py#L397-L411) is three 128-token blocks, which is **384 tokens**.

<!-- figure: tpu-block-slot flush -->

</details>

Now, how much memory do we actually have for the KV cache? [The worker runs the model with dummy inputs](https://github.com/vllm-project/vllm-torchtpu/blob/10e18cc454c121c8a3f1558391a458984d3fc34e/src/vllm_torchtpu/worker/tpu_worker.py#L759-L807) at our largest token bucket (8,192 tokens) to find out.

Source: [Startup log (lines 2590–2591)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L2590-L2591)

```text
03:19:53 total_hbm_limit_gb=94.74GiB | total_hbm_limit_cap_gb=85.26GiB
         total_hbm_used_gb=4.41GiB | ... | total_hbm_avail_gb=80.85GiB | profile_run=ran
03:19:53 TPU KV cache size: 7,863,607 tokens, Maximum concurrency for 16,384 tokens per request: 479.96x
```

Since we set `--gpu-memory-utilization` to 0.9 earlier, each worker can use up to 85.26 GiB of its 94.74 GiB of HBM. By the time the profiling run finishes, 4.41 GiB is already in use (most likely for model weights and other runtime allocations) leaving us with 80.85 GiB for the KV cache.

#### 4. Compilation and warmup

You can follow along in the log as the runner compiles each of the token buckets we saw earlier.

Source: [Startup log (lines 3805–5261)](https://github.com/junuxyz/mlsys-notes/blob/edc710fa9a5b2a63dcc76c16f4e965da2a4f2356/labs/tpu-experiments/bench-and-profile/results/startup-max-seqs-128.log#L3805-L5261)

```text
03:20:23 Compiling FX graph for range (16, 16)
03:21:13 Compiling FX graph for range (32, 32)
...
03:28:03 Compiling FX graph for range (8192, 8192)
...
03:29:16 init engine (profile, create kv cache, warmup model) took 737.46 s (compilation: 552.03 s)
03:29:20 Starting vLLM server on http://127.0.0.1:8000
INFO:     Application startup complete.
```

Overall, cold startup took about 13 minutes, and vLLM reported **about 9 minutes** of compilation time.

<!-- /timeline -->

## Benchmarking on TPU

Benchmarks are used to measure how the inference engine performs under a particular workload. While `vllm serve` is running, the benchmark client sends requests and times the replies.

### Terminologies

Here are a few terms worth going over before we move on.

*Input sequence length* (ISL) counts the tokens in a prompt. *Output sequence length* (OSL) counts the tokens in the reply. For example, `8K1K` means prompts of up to about 8,192 tokens and replies of up to about 1,024 tokens.

*Concurrency* counts requests the client has sent that haven’t finished yet. At `C64`, the client allows up to 64 such requests at once. *Request rate* measures how many requests arrive per second. Here are two common ways to send requests:

- **Closed-loop**: New requests are sent as previous requests finish, keeping the number of concurrent requests roughly constant. For example, say we set `--max-concurrency 8` and keep `--request-rate inf`. The client sends eight requests right away, then sends a new one whenever one finishes.
- **Open-loop**: New requests arrive according to a **predefined** arrival process, independently of when previous requests finish. For example, say we set `--request-rate 8` and omit `--max-concurrency`. The client schedules eight requests per second on average. If requests arrive faster than the server can process them, they start piling up in the waiting queue.

> [!NOTE] Concurrency vs Batch Size
>
> When you first learn about LLM inference, you'll probably hear a lot about _batch size_. In practice, though, it's hard to control the exact batch size when serving requests. We can set an upper limit with `--max-num-seqs`, but the scheduler decides how many requests to batch together at each step.
>
> Oftentimes, what we _can_ control on the client side is concurrency, explained above.
>
> In a closed-loop benchmark (e.g., `--request-rate inf --max-concurrency 8`), as long as we have enough requests left to send, we can keep concurrency close to the limit by sending a new request as soon as one finishes. In an open-loop benchmark (e.g., `--request-rate 8` without `--max-concurrency`), requests arrive independently of when previous requests finish, so the actual concurrency depends on both the arrival rate and how long each request takes.

### Choosing workloads

How do we decide which workloads to benchmark? Let’s go over three representative approaches.

**Trace-based workloads**

<!-- figure: bench-trace flush -->

We can take a trace from a running service and replay the requests using the recorded timestamps. This is about as close as we can get to the traffic the service actually received. I see more and more companies and labs ([ex](https://particle.ai/blog/tracebench-agentic)) favoring this method. This approach still has a few caveats, though. Usually for the sake of privacy, the original tokens may have been replaced with randomized tokens, and the trace might only cover a small slice of the traffic. Replaying it can also be pretty expensive compared to the other two approaches. If you’re interested, I have some [experiments](https://github.com/Prasannajaga/deployment-guide) on trace-based workloads (AgentX and the [Mooncake trace](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces)) using multiple H100s you can check out.

**Domain-specific / custom workloads**

<!-- figure: bench-domain flush -->

We can also use datasets that represent popular use cases for LLMs, such as chatting or programming. These are used to measure domain-specific, realistic serving scenarios and also for accuracy tests. For example, speculative decoding is known to be data-dependent (it differs a lot based on what workload you are running), so we use real datasets such as [GSM8K](https://huggingface.co/datasets/openai/gsm8k) or [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) to measure speedups.

**Random Synthetic workloads**

<!-- figure: bench-random flush -->

We generate random tokens and set the ISL, OSL, and concurrency independently. `vllm bench` supports this out of the box, so it’s pretty straightforward to run. While random tokens are a long way from what we’d see in a real serving workload, they make it easy to control the experiment (e.g., running concurrency sweeps) and measure the raw performance of the engine. In fact, you’ll often see performance PRs still using `vllm bench` with a few representative input and output lengths as evidence.

## Random Synthetic workloads

For the following sections, we’ll use random prompts (the third approach I mentioned just above) so we can repeat the same distribution of input and output lengths at each concurrency level. Of course there is a caveat in that the actual content of a prompt can affect inference performance. For example, Qwen3.5-35B-A3B is a Mixture-of-Experts model, and different workloads can lead to different expert routing patterns and load imbalance. Still, random prompts give us a convenient way to study how performance changes with sequence length and concurrency while keeping the workload easy to reproduce, so we'll use them here.

### Choosing the sequence lengths

![SemiAnalysis explains the input and output lengths for chat, reasoning and summarization, and how it varied prompt lengths.](../assets/notes/vllm-tpu-benchmarking/excerpt-inferencemax.png)

*[SemiAnalysis’s original InferenceMAX article](https://newsletter.semianalysis.com/p/inferencemax-open-source-inference)*

How long should we make our prompts and replies? It really depends on the workload you or your organization is trying to serve. But for measuring general performance, three combinations (`1K1K`, `1K8K` and `8K1K`) from SemiAnalysis’s [InferenceX](https://inferencex.semianalysis.com/about) (formerly InferenceMAX) seem a reasonable place to start. Following [InferenceX](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/bench_serving/benchmark_serving.py#L269-L276), we sample ISL and OSL independently from roughly 80% to 100% of their targets.

<!-- figure: bench-shapes flush -->

We’ll run each of the three workloads at the same ten concurrency levels, from C1 to C512.

### Example. 8K1K at C1

Let’s start with `8K1K` at C1. We’ll use this workload throughout the rest of the post. At C1, the client waits for each reply to finish before sending the next prompt.

```bash
model=Qwen/Qwen3.5-35B-A3B-FP8
isl=8192
osl=1024
min_ratio=0.8
read -r input_center output_center range_ratio < <(
    awk -v i="$isl" -v o="$osl" -v r="$min_ratio" 'BEGIN {
        mid = (1 + r) / 2
        printf "%.0f %.0f %.2f\n", i * mid, o * mid, (1 - r) / (1 + r)
    }'
)
concurrency=1
prompts=32

vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
    --model "$model" --dataset-name random \
    --random-input-len "$input_center" --random-output-len "$output_center" \
    --random-range-ratio "$range_ratio" --ignore-eos \
    --temperature 0 --seed 42 --request-rate inf \
    --max-concurrency "$concurrency" --num-prompts "$prompts" \
    --metric-percentiles 50,90,99
```

_Hover over each configuration to see its details._

Since vLLM's configuration logic is a bit different, I've added a little custom script to get the middle value and apply `--random-range-ratio` to make ISL and OSL vary from 80% to 100%.

```bash
--request-rate inf --max-concurrency "$concurrency" \
```

As explained above, if we set max concurrency with `--request-rate inf`, this is a closed-loop benchmark where the client first reaches the concurrency limit, then sends a new request as soon as one finishes.

> [!NOTE]
> While there is an additional warmup flag as an option, which runs requests before measuring, I [found](https://github.com/vllm-project/vllm-torchtpu/pull/5162) it doesn't really help performance and thus excluded it.

## Automating benchmarks

We’ve just looked at the `8K1K` C1 setup.

While we can manually change ISL, OSL, and concurrency levels, this is a pretty tedious job. Thankfully, vLLM offers a built-in sweep function you can run conveniently to automate this. You also don't need to serve the model separately but can launch it in the same script as well.

### `vllm bench sweep serve`

As the name suggests, `vllm bench sweep serve` sweeps over the [Cartesian product](https://en.wikipedia.org/wiki/Cartesian_product) of engine configurations (`--serve-params`) and client configurations (`--bench-params`). The base commands are `--serve-cmd` and `--bench-cmd`.

Conceptually, it is:
```python
for engine_config in serve_params:
    for client_config in bench_params:
        run_benchmark(engine_config, client_config)
```

This is because each different engine configuration needs to pay the price of a cold startup, which can lead to many minutes per iteration. Keeping it in the outer loop can launch the engine minimally. In fact, we omit `--serve-params` here, so we only launch the engine once and sweep over different ISL / OSL / Cs.

<!-- figure: bench-runs flush -->

```bash
model=Qwen/Qwen3.5-35B-A3B-FP8
serve_cmd="vllm serve $model --host 127.0.0.1 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --kv-cache-dtype fp8 --attention-backend CUSTOM \
    --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs 512 \
    --gpu-memory-utilization 0.9 --no-enable-prefix-caching --block-size 256 \
    --limit-mm-per-prompt '{\"image\":0,\"video\":0}' \
    --default-chat-template-kwargs '{\"enable_thinking\":false}'"

bench_cmd="vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
    --model $model --dataset-name random \
    --ignore-eos --temperature 0 --seed 42 --request-rate inf \
    --metric-percentiles 50,90,99"
```

Or you can save these as commands like I did ([`serve_cmd.sh`](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/serve_cmd.sh) and [`bench_cmd.sh`](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/bench_cmd.sh)).

We won't go over the parameters since we've already gone through them earlier. The only thing I did have to change for the [sweep](https://github.com/junuxyz/mlsys-notes/blob/65e1d12f03a08cb658fd2eb793f85c601ad4ef05/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/result.log#L1-L38) was setting `--max-num-seqs` to 512, since the original limit of 128 would limit the scheduler to 128 sequences per step even with 512 requests in flight.

For the client, I used [`generate_clients.py`](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/generate_clients.py) to generate [`clients.json`](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/clients.json) with different combinations of ISL, OSL and concurrency. Here’s the [entry for `8K1K` at C64](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/clients.json#L114-L120).

```json
{
  "random_input_len": 7373,
  "random_output_len": 922,
  "random_range_ratio": 0.11,
  "max_concurrency": 64,
  "num_prompts": 256
}
```

Here’s a shorter version of the [sweep command I ran](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/command.txt).

```bash
vllm bench sweep serve \
    --serve-cmd "$serve_cmd" --bench-cmd "$bench_cmd" \
    --bench-params clients.json --num-runs 1 \
    --server-ready-timeout 3600 \
    --output-dir ./results --experiment-name qwen35-sweep --show-stdout
```

> [!NOTE]
> `vllm-torchtpu` also provides an all-in-one script for model serving + benchmarking + profiling in [`run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/b677baffa0ae11484f1bd287a7839fc7e1c4d504/scripts/vllm/benchmarking/run_benchmarks.sh) for some models. Check [this documentation](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/benchmarking/#automated-benchmark-harness-run_benchmarkssh) for more.

## Interpreting the benchmark results

> [!NOTE]
> Again, our focus here is on **how to run benchmarks and interpret the results**. To get the most out of the hardware, we’d need to tune the engine configuration/parameters for each workload.

### Benchmark Metrics

As we increase concurrency, we’ll look at how much work the server handles each second (**throughput**) and how long each user waits (**latency**).

There are already plenty of great resources ([ex](https://handbook.modular.com/llm-inference-basics/llm-inference-metrics/)) explaining throughput and latency metrics, so I won’t go over each of the definitions. If needed, use the diagram below as a quick recap that summarizes the main metrics we're going to use.

<!-- figure: bench-latency flush -->

I do want to spend a little more time on the two metrics - TPOT and ITL - which are a bit confusing when you first read about them.

### TPOT vs ITL (naming issue!)

First off, if you’re confused about the difference between TPOT and ITL, it is certainly not your fault! Depending on which benchmarking tool or documentation you’re looking at, ITL can mean two different things (or not even exist).

Regardless of the naming issue, since we are working on vllm-torchtpu, we will follow vLLM's definition of TPOT and ITL (I'll explain each in a minute).

Here is vLLM's definition of TPOT and ITL:
- **TPOT (Time Per Output Token)** measures the **average** time per generated token after the first token, calculated once **per request** as `(E2E − TTFT) / (OSL − 1)`.
- **ITL (Inter-Token Latency)** measures the time between consecutive streamed outputs, treating each gap as an individual sample across all successful requests.

<!-- figure: bench-itl-tpot flush -->

For example, say we get an OSL of 11 tokens from a request, and 9 of the 10 gaps between streamed outputs last 7 ms each while one lasts 92 ms. Since TPOT is the average time per generated token per request, the request's TPOT is $(9 × 7 + 92) / 10 = 15.5 \text{ms}$. For ITL, vLLM keeps all ten gaps as separate samples, including the long pause.

![InferenceX lists inter-token latency as another name for time per output token.](../assets/notes/vllm-tpu-benchmarking/excerpt-inferencex.png)

*[InferenceX documentation](https://inferencex.semianalysis.com/glossary/time-per-output-token)*

If we look at SemiAnalysis InferenceX first, even though they describe TPOT and ITL as interchangeable in their documentation (at least based on today's commit), their own synthetic benchmark implementation differentiates ITL and TPOT.

Source: [benchmark_serving.py (lines 442–448)](https://github.com/SemiAnalysisAI/InferenceX/blob/b5084a574795f131980ef6f28a2456614aa91c78/inferencex-e2e/infx/bench_serving/benchmark_serving.py#L442-L448)

```python
tpot = 0
if output_len > 1:
    latency_minus_ttft = outputs[i].latency - outputs[i].ttft
    tpot = latency_minus_ttft / (output_len - 1)
    tpots.append(tpot)
all_tpots.append(tpot)
itls += outputs[i].itl
```


![AIPerf defines ITL as the average time between consecutive tokens in a request, excluding the wait for the first token.](../assets/notes/vllm-tpu-benchmarking/excerpt-aiperf.png)

*[NVIDIA AIPerf documentation](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#inter-token-latency-itl)*

On the other hand, [NVIDIA’s AIPerf](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#inter-token-latency-itl) uses ITL for the per-request average that vLLM and InferenceX call TPOT. It calls the individual gaps between streamed outputs [inter-chunk latency (ICL)](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#inter-chunk-latency-icl).

**Why do we even need to measure both?**

While they are pretty similar, TPOT focuses on how fast a response streams on average, whereas ITL tells us how consistently it streams. So TPOT is used more for overall interactivity, while ITL (especially its tail percentiles) is used to investigate how smoothly tokens arrive. We'll see right below how each is used.

### Pareto curve

One way to summarize a concurrency sweep is to plot throughput against interactivity. If you’ve watched a few AI infra talks, you may have seen something like this.

![Slide from an NVIDIA GTC 2025 talk showing throughput per megawatt versus tokens per second for one user on Hopper and Blackwell.](../assets/notes/vllm-tpu-benchmarking/gtc-2025-pareto.png)

*[NVIDIA GTC 2025 talk](https://www.nextplatform.com/ai/2025/10/21/software-pushes-the-ai-pareto-frontier-more-than-hardware/1639489)*

On the x-axis we plot **per-user decode speed** (`tokens/s/user`, also called *interactivity*). We get this by dividing 1,000 by the median TPOT (but you can also use P90 or P99 TPOT instead) in milliseconds. On the y-axis, we plot the **output throughput** of the v7x-8 host (`tokens/s/host`). Let’s plot our own [sweep results](https://github.com/junuxyz/mlsys-notes/blob/main/labs/tpu-experiments/bench-and-profile/results/ironwood-sweep/summary.csv).

<!-- figure: bench-interactivity flush -->

(Feel free to switch between workloads. We’ll stick with `8K1K` below.)

As we increase concurrency from right to left, throughput generally goes up while generation speed per user goes down. This illustrates the [well-known tradeoff](https://newsletter.semianalysis.com/i/175636504/the-fundamental-trade-off-between-throughput-toksgpu-and-latency-interactivity-toksuser) between throughput and interactivity in LLM serving.

Why do we use a Pareto curve? Different applications have different interactivity requirements. A chatbot might benefit from faster generation, while offline batch processing might prioritize maximizing throughput. The Pareto curve gives us a handy way to estimate how much throughput we can get for a given interactivity requirement.

Suppose we’re happy with a median generation speed of at least **100 tokens/s/user**. If we look at the graph, at C32, we get <button type="button" data-plot="bench-interactivity" data-point="8k1k 32 P50">110 tokens/s/user</button> with an output throughput of **3,264 tokens/s**. Increasing concurrency to C64 gives us 4,417 tokens/s, but our generation speed drops to <button type="button" data-plot="bench-interactivity" data-point="8k1k 64 P50">75 tokens/s/user</button>, falling below our target.

We could run a finer-grained concurrency sweep between C32 and C64 to see how much more throughput we can squeeze out while still meeting our interactivity requirement.

### Reading tail latency

While we’ve used median TPOT for the Pareto curve, tail latency (P90, P99) is also important and considered in production for user experience. Tail TPOT tells us how slowly a response can stream on average while tail ITL captures individual pauses during generation. These pauses can be particularly noticeable in aggregated serving where [prefill requests can interrupt ongoing decode steps](https://www.usenix.org/conference/osdi24/presentation/agrawal).

Let’s first look at P50, P90 and P99 TPOT for each workload.

<!-- figure: bench-tpot flush -->

We can see that P50, P90 and P99 TPOT stay pretty close to each other across the three workloads. For `8K1K`, even at C512, <button type="button" data-plot="bench-tpot" data-point="8k1k 512 P99">P99 TPOT (76.13 ms)</button> is only about 11% higher than <button type="button" data-plot="bench-tpot" data-point="8k1k 512 P50">the median (68.80 ms)</button>. So the slower replies still streamed at a fairly similar speed on average.

This time let's see how evenly the decode tokens arrive.

<!-- figure: bench-sweep flush -->

There is a bigger change compared to TPOT here. Take a look at how the three lines start to split apart for `8K1K`. Between <button type="button" data-plot="bench-sweep" data-point="8k1k 8 P99">C8</button> and <button type="button" data-plot="bench-sweep" data-point="8k1k 16 P99">C16</button>, P99 ITL jumps to nearly **100 ms**, while P90 is still almost the same as median. As we increase concurrency to <button type="button" data-plot="bench-sweep" data-point="8k1k 128 P90">C128</button>, it pulls away from the median and almost catches up to P99. We see a general trend where increasing concurrency leads to more ITL spikes.

So far, we’ve only considered median generation speed as interactivity when choosing our concurrency limit. But what if we also want the majority (99%) of the gaps between streamed outputs to stay within **20 ms**?

At <button type="button" data-plot="bench-sweep" data-point="8k1k 32 P99">C32</button>, we’re generating <button type="button" data-plot="bench-interactivity" data-point="8k1k 32 P50">110 tokens/s/user</button>, but our P99 ITL is 99.27 ms, so we no longer meet both requirements. <button type="button" data-plot="bench-sweep" data-point="8k1k 8 P99">C8</button> now gives us the highest throughput that satisfies both latency requirements, bringing our output throughput down from **3,264 to 1,232 tokens/s**.

As we can see, even with the same hardware and serving configuration, the throughput we can achieve depends on how strict our latency requirements are.

## Wrapping up

We’ve gone from understanding what happens when `vllm serve` runs to automating benchmark sweeps across different input lengths, output lengths and concurrency levels, and finally interpreting the results.

While we’ve used Qwen3.5 on Ironwood throughout this post, most of what we’ve covered here should serve as a useful starting point for benchmarking other models and accelerators as well.

Hope this was helpful, and feel free to reach out if anything was unclear!
