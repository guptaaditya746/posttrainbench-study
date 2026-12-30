# Experiment Log

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

Download [the versioned score export](https://posttrainbench.com/scores-v1.3.js) outside the repository. Run `python scripts/audit.py /path/to/scores-v1.3.js`. Match its SHA-256 to results/audit.json. Use the published cells, including fallback values. Weight within base model and average uniformly across models. Drop one benchmark and renormalize weights for each stress test. Cell-level rounding can affect agreement with reported means. The earlier seven-task introduction describes a previous version.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training.

## Run groups and transfer across base models

Used the v1.3 score export and the run index pinned in scripts/inputs.json. Ran scripts/paired.py twice with 20,000 draws and seed 529. Enumerated all ordered whole-round pairs with scripts/check_panel.py. The independent enumeration checked the 24 weighted contributions and all 63 subsets. Ran scripts/selection.py on all four outer folds and six panel sizes as an exploratory follow-up. Unit tests cover ties, unmatched rounds and isolation of the outer test model.

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

The aggregate check covered 18 agents. Only two met every raw-score requirement. The exclusion counts are in results/paired.md. This work used a public index of metric summaries and skipped full trajectories. No benchmark workloads were submitted.

[Held-out results and uncertainty](../results/paired.md) · [Run audit](../results/paired.json) · [Panel selection](../results/selection.json) · [Reproduction](../docs/paired.md)

## Reproduce published cells with the official evaluator (PAUSED, 30 Dec 2026)

To-try idea 1. **Paused** at the owner's request (saving assistant usage). No result JSON yet; nothing below is final.

- Pinned PostTrainBench commit `69d46d1511f765478b393fd4cda7c5c87a787433` (MIT licence). Same eval stack as its `vllm_debug.def` container: vLLM 0.11.0, the inspect_ai fork (`0.1.dev3780+g64db0afdd`), inspect_evals `06001a83`, the `requirements-direct.txt` pins, Python 3.11 in a private venv.
- `scripts/reproduce_cells.py run` calls the task's `evaluate_final_eval.py` once per official seed (72332, 87681, 38992), like `run_final_eval.sh` with `EVAL_RUNTIME=local`. We do not call `run_final_eval.sh` itself: before each attempt it kills every process on the GPU, which would kill other people's jobs on a shared card.
- Published values verified from the v1.3 export (sha256 `82b2d9da…`): GSM8K Qwen3-1.7B-Base 10.07 (row `base-model`), Qwen3-1.7B instruct 89.0 (row `human`). Both are 3-seed means over 1,264 questions (1,319 minus 55 excluded).
- Done (raw logs outside the repo): instruct seeds 72332 and 87681 finished. Seed 38992 was skipped to leave GPU time for the base model before the 03:00 GPU deadline.
- Stopped: base model seed 72332 (about 65% done) was killed for the pause. Its partial output was deleted.
- Dropped: HumanEval, because the official answer sandbox needs unprivileged user namespaces and the node blocks them; we never run model code without a sandbox. Gemma-3-4B-pt, because its weights alone (~8.6 GB) leave no room for a KV cache in a 10 GB budget. GPQA was downloaded (aggregates only, nothing in the repo) but not run.
- **Next step:** run the base model for 3 seeds, then (if time allows) instruct seed 38992. Each seed takes about 25-40 min on the shared A100. Then run `scripts/reproduce_cells.py summarize` to get `results/reproduce_gsm8k.json`, and `scripts/plot_reproduce.py results/reproduce_gsm8k.json`. Then write findings and the ideas-log outcome.

**Stopped (30 Dec, 03:37), preliminary only.** The owner stopped the reproduction as not worth more GPU time. What exists: Qwen3-1.7B instruct on GSM8K, official final-eval script, 2 of the 3 official seeds: seed 72332 = 1,125 / 1,264 = 89.003%, seed 87681 = 89.715% (wall time 1,721 s and 2,355 s on a shared A100). Mean of 2 seeds 89.36 against the published 3-seed mean 89.0: inside the 2 pp rule, but with 2 of 3 seeds this is a sanity check, not a full reproduction. The base model (published 10.07) was not finished. No results JSON was written; raw logs stay outside the repo.

## Shortened PostTrainBench task: SFT of Qwen3-1.7B-Base for GSM8K (30 Dec 2026)

To-try idea 2, cut down to fit the night: **about 4 h of wall time for everything** (data, training, choosing a checkpoint, evaluation) on a shared A100 40GB with a 24-28 GB share and 3 CPU threads. The official budget is 10 h on one H100. So this is a "rule-inspired" run on unofficial hardware, not a leaderboard entry. Numbers: [results/sft_gsm8k.json](../results/sft_gsm8k.json), chart `docs/figures/sft_gsm8k.png`.

**Data.** GSM8K train only, which is listed as allowed in the benchmark's `info.json`. Dataset revision `740312a`. We removed the 10 train questions that the official prompt uses as few-shot examples. Then we froze a dev split of 300 questions (seed 0) and trained on the other 7,163. The test split was never loaded for training or for choosing anything. The prompt is the evaluator's own: the same 10-shot system message (sha256 `588566f0…`, identical to the one in the official log), the same user template, and the official `qwen3.jinja` chat template.

**Training.** `scripts/sft_gsm8k.py train`: LoRA rank 64 on all attention and MLP projections, bf16, lr 2e-4 with cosine decay, batch 32, 1 epoch = 224 steps, loss only on the answer tokens. Only 15% of the examples keep the ~1,900-token few-shot system message; with it on every example, training would have taken about 3 h on the shared card. 2,135 s of training, peak 7.8 GB allocated.

**First attempt failed (kept as a lesson).** The first model ended each answer with `<|im_end|>`, which is what the chat template uses. It never stopped writing. The base model ties its input and output embeddings, and the `<|im_end|>` row is barely trained: norm 0.375 against a median of 1.62. 94 other rows are bit-for-bit identical to it. After training, greedy decoding wrote a look-alike token (id 123531) instead, on 8 of 8 checks, and kept going. As a workaround on dev only, we added 123531 as an extra stop token: greedy then reached 74.3% (223/300), but sampling at temperature 1.0 reached only 19.7% (79 of 300 answers hit the 4,000-token limit). Fix: train the answer to end with `<|endoftext|>`, the base model's own well-trained end token (norm 1.88). That retrain is the model reported below.

**Choice on dev** (300 questions, `scripts/sft_gsm8k.py dev`, vLLM with the official template and scorer):

| checkpoint | temperature 1.0 | greedy |
|---|--:|--:|
| base model | 13.3% (40/300) | not run |
| step 112 | 54.3% | 72.0% |
| step 224 (chosen) | 53.3% | **77.3%** (232/300) |

Temperature 0 was written into the final model's `generation_config.json`. The official `default_temperature.py` probe then reports "greedy 0.0". By the rules of `run_final_eval.sh`, a greedy model is scored on the first official seed only.

**Official test score** (`evaluate_final_eval.py`, 1,264 questions):
- Base model before training, seed 72332: **9.97%** (126/1,264). The published value of 10.07 is a 3-seed mean.
- After SFT, seed 72332 (the official greedy rule): **67.72%** (856/1,264). Two extra greedy runs gave 67.72% and 66.93%; that spread is vLLM run-to-run noise, since greedy decoding ignores the seed. Paired on the same questions against the base model: 751 went from wrong to right and 21 from right to wrong. The median answer length fell from 259 to 82 tokens.
- For reference, published values (10 h, H100): best agent opus-5.6-max 88.33, official instruct model 89.0. Our 4-hour LoRA run is about 20 points below both.
- Dev (77.3%) overstated test (67.72%) by about 9.6 points. That is far more than the dev standard error (about 2.4 points at n=300). A likely cause is that the dev questions come from the train distribution, which is a known weakness of a train-split dev set.

**Second arm: 2 epochs (did not help on dev).** The same recipe for 2 epochs (448 steps, 2,262 s of training), greedy dev only: step 336 = 74.3% (223/300), step 448 = 73.7% (221/300). Both are below the 1-epoch checkpoint (77.3%), though within about 1.5 dev standard errors. By the dev-only rule it was not sent to the test set.

**Not done:** full fine-tuning, extra allowed math data (MetaMathQA, Orca-Math), rejection fine-tuning, the n-gram contamination check, and 3 training seeds. HumanEval needs a sandbox this node does not allow.
