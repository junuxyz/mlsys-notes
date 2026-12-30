# Code blocks

How code looks on this blog, how to write it, and how command flags explain themselves. Every example on this page goes through the same renderer as the posts.

## The block

Every fenced block gets the same light editor window: three dots, a tinted bar with a copy button, line numbers and GitHub's light colors. There are no variants to choose from. The word after the fence only decides the syntax colors.

```python
def pick_bucket(tokens: int, paddings: list[int]) -> int:
    """Smallest compiled shape that fits this step."""
    for size in paddings:
        if tokens <= size:
            return size
    raise ValueError(f"{tokens} tokens exceed the largest bucket")
```

Source: `tpu_runner.py`, simplified

A paragraph that starts with `Source:` directly before or after a block moves into the bar, as it did here. Use it for the file or function the code comes from.

| What you have | Fence |
| --- | --- |
| Commands to run | `bash` |
| Source code | `python`, `cpp`, `rust` … |
| Logs, output, drawings made of text | `text` |

### Write commands

Put one flag on each line, with the backslash at the end. Pack related flags on one line only when the command is long and the flags belong together.

```bash
vllm serve "Qwen/Qwen3.5-35B-A3B-FP8" \
    --host 127.0.0.1 \
    --tensor-parallel-size 8 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.9
```

- Leave out prompt characters such as `$`, because they get copied too.
- Cut log lines that don't help and leave `...` where they were.
- Paste text, never a screenshot of a terminal.

## Flag cards

A flag with a dotted underline has an explanation. Pointing at it, tapping it or reaching it with the keyboard opens a card. The same card works in a sentence, for example on `--max-num-seqs`.

### Add the explanations

The explanations live in one JSON file per tool in `blog/flags/`. A post opts in through `blog/posts.json`.

```json
"slug": "vllm-torchtpu-benchmarking",
"flags": "flags/vllm-torchtpu.json"
```

Each flag gets one sentence.

```json
"--random-input-len": "Input tokens per request (ISL).",
"--save-result": "Save the results to a JSON file."
```

Every known flag in a `bash` block or in inline code picks up its card automatically. Inside links and headings flags stay plain. The build prints a warning for any flag in a command that has no explanation.

### Write a good one

One plain sentence that says what the flag does, the way you would tell a friend. Nothing else.

- For a flag that takes a value, say what the value sets. Start with How many, Which, Max or Folder. "Max requests in flight at once."
- For an on/off flag, start with a verb. "Save the results to a JSON file."
- Explain a special value in the same sentence only if needed to read the command. "How many requests to send per second (inf adds no delay)."
- Use the terms the post defines, such as ISL and OSL, instead of new words for the same thing.
- Skip dictionary wording. "How many tokens go in one KV cache block." beats "Number of tokens in one KV cache block."
- Leave out effects, advice and what the value means in this post. Those belong in the prose.
- Stay under about 80 characters, so the card is one or two lines.

### How it looks

The card is one sentence in one text style. It needs no hierarchy, so anything that adds one is noise.

- **One size, one weight, one color.** No title, no gray second line, no code font.
- **No parts.** No tip, icon, label or divider. A soft shadow is enough to lift the card off the page.
- **Close and aligned.** The card sits 6px from its flag, and its text starts where the flag starts. That is what ties the two together.
- **Highlight only the flag.** Never the whole line, and never the value next to it. The tint is pale, blue in a command and pink in a sentence.

| Part | Value |
| --- | --- |
| Underline | `#c3d1e6` in commands, `#ecbdd2` in prose, 1px dotted |
| Highlight | `#e9f0fc` in commands, `#fbe8f0` in prose |
| Text | The body text color, 15px regular |
| Card | White, radius 10px, at most 340px wide |

### How it behaves

- **Position.** Above the flag, or below when there is no room above. Never off to the side of the block.
- **Moving through a list.** The card stays in the same column and changes in place. It doesn't slide.
- **Out of the way.** The card ignores the pointer, so the flags behind it can still be reached.
- **Mouse.** Opens after 90 ms, so crossing the code stays quiet. Scrolling never opens a card. The pointer is the normal hand, not a question mark.
- **Click or tap.** Keeps the card open, and its text can be selected, until the next click or tap outside it.
- **Keyboard.** Tab reaches a block once, arrow keys move between its flags, Escape closes.
- **Reduced motion.** No fade for readers who turned motion off.
- **Content.** Text only. No links, buttons or images.
- **No instructions.** The dotted underline is enough, so never add "Hover a flag for help".

## Where it lives

| File | Holds |
| --- | --- |
| `blog/code-blocks.mjs` | Syntax colors, markup, flag matching |
| `blog/theme/style.css` | Styles, under "Code blocks" and "Command flags" |
| `blog/theme/code.js` | Copy and the card |
| `blog/flags/*.json` | The explanations |
| `blog/design/code-blocks.md` | This page |
