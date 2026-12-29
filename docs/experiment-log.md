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
