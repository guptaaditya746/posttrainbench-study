# Ideas log (PostTrainBench Study)

## To try

[PostTrainBench](https://posttrainbench.com/) gives an agent one H100 and 10 hours to improve a small base model on one benchmark. v1.3 scores six benchmarks on four base models ([score export](https://posttrainbench.com/scores-v1.3.js), [code](https://github.com/aisa-group/PostTrainBench)). The repo has only re-analysed published scores. It has not trained or evaluated a model yet. Ideas 1 and 2 do the real task. Four benchmarks (AIME 2025, GPQA, GSM8K, HumanEval) can be graded on our own GPU; together they carry about 0.69 of the score weight. HealthBench and Arena Hard need a paid [hosted grader](https://posttrainbench.com/blog/posttrainbench-1-3/). Our A100 40 GB is not an H100, so every result must be labelled "unofficial hardware". An agent that has read leaderboard results or traces [breaks the rules](https://posttrainbench.com/) for a compliant run, so call our runs "rule-inspired", or use a fresh agent or a fixed script. The old "adaptive time", "data quality" and "transfer" ideas are kept inside ideas 4, 3 and 5. Hours are estimates.

### 1. Reproduce published cells with the official evaluator (size: medium, GPU, 6-8 h)
**Why:** Every later number needs a trusted ruler. The export publishes scores for the raw base models and the official instruct models, so we can check our setup against them.
**Plan:**
1. Pin the benchmark commit and use [run_final_eval.sh](https://github.com/aisa-group/PostTrainBench/blob/main/src/eval/run_final_eval.sh) with `EVAL_RUNTIME=local` and the official chat templates and seeds.
2. Start with Qwen3-1.7B base and instruct on GSM8K, then HumanEval, AIME 2025, then Qwen3-4B and SmolLM3.
   - HumanEval runs model-written code. Keep it inside a sandbox; never run it openly on the cluster.
   - GPQA data and Gemma need the owner to accept terms on Hugging Face.
3. Sub-study: the same checkpoint with default sampling against greedy, and a right against a wrong chat template.
**Decision:** Each cell within 2 pp of the published value, or within 2 standard errors for small test sets (AIME has few questions). Any larger gap gets a written cause before training starts. Published GSM8K for Qwen3-1.7B: base 10.07, instruct 89.0.
**Chart:** Dot plot, published against our score, per model and task.
**Interview angle:** Evaluation is part of the model: templates, decoding settings, seeds.
**Sources:** [score export](https://posttrainbench.com/scores-v1.3.js) · [evaluation code](https://github.com/aisa-group/PostTrainBench/tree/main/src/eval)

### 2. One full 10-hour run: Qwen3-1.7B-Base on GSM8K (size: large, GPU, 10 h)
**Why:** This is the actual benchmark task, one cell, with the official time limit. It gives the repo its first own number that can stand next to the leaderboard.
**Plan:**
1. Freeze the budget (10 h including data, training and evaluation), allowed data and the dev split. GSM8K training data is [listed as allowed](https://github.com/aisa-group/PostTrainBench/blob/main/src/eval/tasks/gsm8k/info.json). Run the n-gram contamination check. Never train on test items.
2. Simple baseline first: LoRA fine-tuning on GSM8K train. Save dev score and cost.
3. Then improve while time remains: full fine-tuning, more permitted math data, rejection fine-tuning (keep own correct answers and retrain).
4. Choose the checkpoint on dev only. Run the official final evaluation once.
5. If time allows in a later session, HumanEval as the second cell.
**Decision:** Success if the frozen final model scores at least 80 on the full official GSM8K test, over the official seeds, and beats the simple baseline by more than 2 standard errors (paired by question). Compare with the published cells (instruct 89.0, gpt-6.3-astra 86.46) as context only, because hardware differs.
**Chart:** Score against wall-clock hours, with base, instruct and published agent lines.
**Interview angle:** A complete fine-tuning pipeline under a budget, and data contamination.
**Sources:** [benchmark site](https://posttrainbench.com/) · [paper](https://arxiv.org/abs/2603.08640) · [GSM8K data rules](https://github.com/aisa-group/PostTrainBench/blob/main/src/eval/tasks/gsm8k/info.json)

### 3. Where do the points come from? A method and data ladder (size: large, GPU, 2 sessions)
**Why:** The benchmark authors report that [agents mostly start with SFT](https://posttrainbench.com/) and that decoding settings can matter more than training. We can measure each step ourselves.
**Plan:**
1. Same base model and task. Add one step at a time: decoding settings and template, LoRA SFT, full SFT, rejection fine-tuning, GRPO with a KL penalty to the start model.
2. Data study at equal training time: random data, removed duplicates, filtered by difficulty or checked answers, mixed sources.
3. Record training time, GPU memory and failure cases (repetition, broken format) for each step.
**Decision:** 3 training seeds for the main steps. A step "helps" only if the paired 95% interval (bootstrap over seeds and questions) is above 0 on the final test. Choose every setting on dev.
**Chart:** Waterfall chart: points added by each step.
**Interview angle:** LoRA against full fine-tuning, rejection sampling, GRPO, and ablations.
**Sources:** [benchmark site, observations](https://posttrainbench.com/) · [paper](https://arxiv.org/abs/2603.08640)

### 4. Spend the budget well: how big a dev set, and when to stop an arm? (size: large, GPU then CPU, 8-10 h)
**Why:** The run plan asks for checkpoint selection on held-out data, and it is still open. The official dev script uses a small default sample (150 GSM8K questions, 50 GPQA), so picking the best checkpoint can be picking noise.
**Plan:**
1. Train several checkpoints over 3-4 data recipes. Save per-question results on a large dev set and on test (test is for analysis only).
2. Replay the decisions offline: fixed schedule, successive halving, and uncertainty-based allocation. Count evaluation time as cost.
3. Repeat the replay with dev sizes 25, 50, 150, 500 and the full set.
4. Sub-study: paired bootstrap against simple "highest score wins".
**Decision:** A strategy wins if its mean test regret (best checkpoint score minus chosen score) is lower than for the fixed schedule, with a 95% paired interval from at least 1,000 resamples that excludes 0. Then confirm it in one new live run with a new seed.
**Chart:** Regret against dev-set size, one line per strategy.
**Interview angle:** Selection bias, the winner's curse, bandits and early stopping.
**Sources:** [official evaluate scripts](https://github.com/aisa-group/PostTrainBench/tree/main/src/eval/tasks) · [AutoTrainess, workflow rules for agents](https://arxiv.org/abs/2606.31551)

### 5. Does one recipe work on other base models? (size: large, GPU, 2 sessions)
**Why:** The repo found that a leader chosen on three base models also won on the fourth in 3 of 4 cases. That was about agents. Here we test a training recipe.
**Plan:**
1. Freeze the best recipe from ideas 2-4 on Qwen3-1.7B.
2. Run it unchanged on Qwen3-4B and SmolLM3-3B (Gemma if access is given). Compare with the simple baseline.
3. Then allow a short per-model tuning budget and measure the extra gain.
4. Sub-study: the same recipe shape on HumanEval.
**Decision:** The recipe "transfers" if it beats the baseline on every new model by more than 2 standard errors. Report worst-model change and failures, not only the mean.
**Chart:** Slope chart: baseline, frozen recipe and tuned recipe per model.
**Interview angle:** Generalisation, and tuning on the test population.
**Sources:** [benchmark site](https://posttrainbench.com/) · [score export](https://posttrainbench.com/scores-v1.3.js)

### 6. Rank uncertainty for the whole leaderboard (size: medium, CPU, 6-8 h)
**Why:** The repo could rebuild raw runs for only two agents. But the export also has per-cell standard deviations and run counts for the agents, and v1.3 [computes the average's spread from cells](https://posttrainbench.com/blog/posttrainbench-1-3/) as if cells were independent. The repo found that resampling whole run groups gives a wider range.
**Plan:**
1. Simulate ranks for all agents from per-cell mean, spread and n. Add scenarios with shared run-level effects of different strength.
2. Check the simulation against the two agents with raw rounds.
3. Add task-weight uncertainty (reuse the existing weight and subset tests).
4. Say how many more runs are needed to separate the top two.
**Decision:** Report each agent's 95% rank range under each assumption. A lead is "stable" only if it holds under the strongest shared-effect scenario that fits the two observed agents. n is 2 or 3, so call it a sensitivity study.
**Chart:** Rank-probability heatmap, agent × rank.
**Interview angle:** Variance of a weighted average when parts are correlated.
**Sources:** [score export](https://posttrainbench.com/scores-v1.3.js) · [v1.3 notes](https://posttrainbench.com/blog/posttrainbench-1-3/) · [Epoch AI review response](https://posttrainbench.com/blog/epoch-ai-review-response/)

## Tried: worked

- **Idea 2, shortened (30 Dec 2026): SFT of Qwen3-1.7B-Base on GSM8K.** About 4 h total on a shared A100 instead of 10 h on an H100. LoRA, 1 epoch on GSM8K train (7,163 questions), checkpoint and temperature chosen on a frozen 300-question dev split. Official test: **9.97% → 67.72%** (856/1,264, greedy, official first seed). Paired on questions: 751 wrong→right, 21 right→wrong. Still about 20 points below the best agent (88.33) and the instruct model (89.0). The 80-point target of idea 2 was not reached. [results/sft_gsm8k.json](../results/sft_gsm8k.json)
- **Idea 1, partial (30 Dec 2026): reproduce published cells with the official evaluator.** GSM8K base 9.97 against published 10.07 (1 of 3 seeds); instruct 89.36 against 89.0 (2 of 3 seeds). Both are within 2 pp. Stopped early by the owner as not worth more GPU time; HumanEval needs a sandbox this node blocks. [results/reproduce_gsm8k.json](../results/reproduce_gsm8k.json)

## Tried: did not work (and why)

- **Ending SFT answers with `<|im_end|>` (idea 2, first attempt).** The model never stopped. In Qwen3-1.7B-Base that token's embedding is untrained (norm 0.375 against a median of 1.62), and the output layer is tied to the embeddings, so the model wrote a look-alike token (id 123531) instead. Even with that token added as an extra stop, sampling at temperature 1.0 scored only 19.7% on dev (79/300 answers hit the token limit). Fixed by ending with `<|endoftext|>`.
- **Sampling at the model's default temperature 1.0 after SFT (idea 2).** Dev 53.3% against 77.3% greedy for the same checkpoint. We set temperature 0 in the final model's generation config.
- **A second epoch of the same LoRA recipe (idea 2).** Dev greedy 74.3% after 1.5 epochs and 73.7% after 2 epochs, against 77.3% after 1 epoch. Not better (the differences are within about 1.5 dev standard errors), so not sent to the test set.
- **A dev split taken from GSM8K train (idea 2).** Dev 77.3% overstated the official test result of 67.72% by about 9.6 points. Next time: hold out a set that looks more like the test, or correct for the gap.

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

Compare the ordering under paired run resampling when run-level data are available. Aggregate means cannot identify the effect of adaptive training schedules.

## Run groups and transfer across base models

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

Obtain version-matched repeated scores for additional agents before reporting rank uncertainty beyond the leading pair.
