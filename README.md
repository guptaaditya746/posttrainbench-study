# PostTrainBench study

**Interview prep:** [60-second pitch, questions, bugs to find and CV bullets](docs/interview.md)

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** An AI agent gets a base model, one H100 and ten hours to improve it. How should it spend that budget?

**Our own run (shortened, unofficial hardware).** About 4 hours of LoRA fine-tuning on GSM8K train raised Qwen3-1.7B-Base from **9.97% to 67.72%** on the official GSM8K test, scored with the benchmark's own evaluator. The best published agent gets 88.33 with 10 hours on an H100. Two lessons from it: the wrong end-of-answer token made the model never stop, and greedy decoding beat the default sampling by 24 points on dev. [Details](docs/findings.md) · [Numbers](results/sft_gsm8k.json)

![Training curve and official scores](docs/figures/sft_gsm8k.png)

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

[Held-out results and uncertainty](results/paired.md) · [Run audit](results/paired.json) · [Panel selection](results/selection.json) · [Reproduction](docs/paired.md)

![Study results](docs/figures/paired.svg)

## Earlier leaderboard audit

For the initial audit I used the published leaderboard. I recomputed all 18 agents' v1.3 averages from the per-task scores. 17 of 18 match the published numbers to two decimals. The last differs by 0.005 (40.725 versus 40.72), likely rounding. Then I asked whether the winner depends on which tasks are counted. **Leaving out any one of the 6 tasks keeps gpt-6.3-astra on top.** The closest call is without gpqamain, where it leads opus-5.6-max by 0.85 points.

![Each agent's score and its range when one task is left out](docs/figures/audit.png)

Leaving a task out moves every agent's score up or down, so the bars overlap. What matters is that the order at the top does not change.

> **Scope.** This study uses public v1.3 results on four base models and six tasks. It measures retrospective agent selection. Training a new model and comparing checkpoints remain open.

## How the audit works

```mermaid
flowchart LR
    A["Published v1.3 export:<br/>agent x base model x task"] --> B["Mean over the<br/>4 base models per task"]
    B --> C["Weighted sum<br/>= agent score"]
    C --> D["Compare with the<br/>published average"]
    C --> E["Drop one task,<br/>rescale the other weights"]
    E --> F["Does the<br/>winner change?"]
```

## Results

Top five agents:

| Rank | Agent | Recomputed | Published | Range when one task is left out |
|--:|---|--:|--:|--:|
| 1 | gpt-6.3-astra | 46.60 | 46.60 | 42.0 to 54.9 |
| 2 | opus-5.6-max | 45.30 | 45.30 | 40.4 to 53.8 |
| 3 | opus-5.5-max | 44.05 | 44.05 | 39.1 to 53.1 |
| 4 | fable-5.2 | 43.88 | 43.88 | 39.3 to 52.2 |
| 5 | fable-5.1 | 42.64 | 42.64 | 37.8 to 50.7 |

Winner when each task is left out:

| Task left out | Winner | Runner-up | Lead (points) |
|---|---|---|--:|
| aime2025 | gpt-6.3-astra | opus-5.6-max | 1.08 |
| arenahardwriting | gpt-6.3-astra | opus-5.6-max | 1.15 |
| gpqamain | gpt-6.3-astra | opus-5.6-max | 0.85 |
| gsm8k | gpt-6.3-astra | opus-5.6-max | 1.61 |
| healthbench | gpt-6.3-astra | opus-5.6-max | 1.82 |
| humaneval | gpt-6.3-astra | opus-5.6-max | 1.23 |

[Raw numbers](results/audit.json) · [Script](scripts/audit.py)

## What this teaches

- **Reproduce before you trust.** Recompute a leaderboard from its parts before drawing conclusions from it.
- **Check that a ranking is stable.** A leave-one-out test shows whether one task drives the result.
- **Preserve whole runs.** Treating each task result as independent can understate variation when the same round affects many results.

## Open work

- Obtain version-matched repeated scores for additional agents before reporting rank uncertainty beyond the leading pair.
- Pin the benchmark version and base models, then test checkpoint selection on held-out tasks. A MIG slice cannot reproduce a ten-hour H100 score.
- Our SFT run is a shortened, single-seed, LoRA-only version on a shared A100 (about 4 h, not 10 h on an H100). It is not comparable to leaderboard entries. Next: full fine-tuning, extra allowed data, rejection fine-tuning, the contamination check and 3 training seeds.
- HumanEval and GPQA cells were not run. HumanEval needs a code sandbox that this cluster node does not allow.

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_audit.py`

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md)

[Project page](https://posttrainbench.com/) · [Sources](NOTICE.md)
