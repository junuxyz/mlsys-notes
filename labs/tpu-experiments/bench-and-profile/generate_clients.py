"""Generate the 30 client configurations from the Ironwood sweep in run order."""

import json

MIN_RATIO = 0.8
WORKLOADS = [(1024, 1024), (8192, 1024), (1024, 8192)]
CONCURRENCIES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def make_run(isl, osl, concurrency, min_ratio=MIN_RATIO):
    midpoint = (1 + min_ratio) / 2
    return {
        "random_input_len": round(isl * midpoint),
        "random_output_len": round(osl * midpoint),
        "random_range_ratio": round((1 - min_ratio) / (1 + min_ratio), 2),
        "max_concurrency": concurrency,
        "num_prompts": min(1024, max(32, 4 * concurrency)),
    }


if __name__ == "__main__":
    runs = [make_run(isl, osl, c) for isl, osl in WORKLOADS for c in CONCURRENCIES]
    print(json.dumps(runs, indent=2), end="")
