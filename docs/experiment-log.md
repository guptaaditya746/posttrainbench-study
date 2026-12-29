# Experiment Log

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

Download [the versioned score export](https://posttrainbench.com/scores-v1.3.js) outside the repository. Run `python scripts/audit.py /path/to/scores-v1.3.js`. Match its SHA-256 to results/audit.json. Use the published cells, including fallback values. Weight within base model and average uniformly across models. Drop one benchmark and renormalize weights for each stress test. Cell-level rounding can affect agreement with reported means. The earlier seven-task introduction describes a previous version.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training.
