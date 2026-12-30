# Findings

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

## Run groups and transfer across base models

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

[Held-out results and uncertainty](../results/paired.md) · [Run audit](../results/paired.json) · [Panel selection](../results/selection.json) · [Reproduction](../docs/paired.md)

## Our own runs with the official evaluator (30 Dec 2026)

**Measuring:** the official GSM8K final-evaluation script from the pinned benchmark commit gives the same numbers here as on the leaderboard. Base Qwen3-1.7B-Base scored 9.97% (published 10.07). The instruct model Qwen3-1.7B scored 89.00% and 89.72% on two seeds (published 89.0). Both gaps are under 0.4 points, inside the 2-point rule. One caveat: these use 1 and 2 seeds, where the published values use 3. [results/reproduce_gsm8k.json](../results/reproduce_gsm8k.json)

**Training:** about 4 hours of LoRA fine-tuning on GSM8K train raised the base model from 9.97% to **67.72%** on the official test (greedy decoding, official first seed). The best published agent reaches 88.33 and the instruct model 89.0, both with 10 hours on an H100. So a simple recipe closes about 73% of the gap between base and instruct, but not the last 20 points. [results/sft_gsm8k.json](../results/sft_gsm8k.json)

Three lessons:
1. **The end token matters.** Ending answers with `<|im_end|>` failed: that token's embedding is untrained in the base model, and 94 other tokens share exactly the same vector. The model never stopped. Ending with the base model's own `<|endoftext|>` fixed it.
2. **Decoding matters as much as training.** The same checkpoint scored 53.3% on dev when sampling at temperature 1.0 (the evaluator's default for this model) and 77.3% with greedy decoding. One line in `generation_config.json` moved it by 24 points.
3. **A dev split taken from train is optimistic.** Dev said 77.3%, the official test said 67.72%.

Limits: 1 training seed, about 4 h instead of 10 h, a shared A100 instead of an H100, LoRA only, no extra data. Not comparable to leaderboard entries.

```mermaid
flowchart LR
    A["GSM8K train<br/>(allowed data)"] --> B["Remove 10 few-shot<br/>questions, freeze<br/>300 dev"]
    B --> C["LoRA SFT, 1 epoch<br/>answer ends with<br/>end-of-text token"]
    C --> D["Choose checkpoint<br/>and temperature<br/>on dev only"]
    D --> E["Official final-eval script<br/>1,264 test questions"]
    E --> F["67.72%<br/>(base 9.97%)"]
```

![Training curve and official scores](figures/sft_gsm8k.png)
