# Results

| File | What it holds |
|---|---|
| [audit.json](audit.json) | Recomputed v1.3 averages for 18 agents, and the winner when each task is left out. |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI checks it still matches. |
| [sft_gsm8k.json](sft_gsm8k.json) | Our own shortened benchmark run: LoRA SFT of Qwen3-1.7B-Base on GSM8K train, scored with the official final-eval script (9.97% before, 67.72% after). Unofficial hardware, about 4 h. |
| [reproduce_gsm8k.json](reproduce_gsm8k.json) | Published GSM8K cells re-measured with the official evaluator (base 1 seed, instruct 2 seeds). |

None of these is an official competition score. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.

## Run groups and transfer across base models

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

[Held-out results and uncertainty](../results/paired.md) · [Run audit](../results/paired.json) · [Panel selection](../results/selection.json) · [Reproduction](../docs/paired.md)
