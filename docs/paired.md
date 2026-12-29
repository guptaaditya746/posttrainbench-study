# Paired leaderboard design

Freeze the existing leaderboard export version and SHA-256. Inspect the published run index for the 10-hour setting. Map agent aliases explicitly. Require the exact reported run count, unique run IDs, finite scores and agreement with each published cell to within 0.0051 percentage points. Restrict run comparisons to fully reconciled agents. State judge versions and failures. Compare the two already identified leaders. Distinct seed identifiers preclude pairing individual trials. Use the same base and benchmark for each contrast.

For fixed tasks and models, draw observed runs with replacement independently inside each agent and cell. Use 20,000 draws, RNG seed 529, and the published weights. Report the 2.5th and 97.5th percentiles and fraction of nonpositive margins. Compare with resampling complete experiment groups instead of individual cells where possible. Match the panel before resampling. Use leave-one-model-out and all nonempty task subsets with renormalized weights on the published panel. Also hold singular base models out in turn, select an agent on the other three, and report test regret relative to the best score on the held-out model. Compute the least task-weight mass redistribution that lets any rival tie the winner via transfers from the largest to smallest paired gap. Report cells affected by missing and incompatible traces, without imputing them or fitting a training schedule to evaluation data.

## Reproduction on a local stage

Use the repository root as the working directory. Download the two public inputs from [the pinned manifest](../scripts/inputs.json) to private local scratch as scores.js and index.json. The index is pinned by dataset revision. The score URL can change, so the loader verifies both hashes and aborts on drift. The viewer metadata includes model aliases, grouped experiment labels and accuracy. The [mapping](../scripts/aliases.json) is explicit and one-to-one. The script reads JSON values only. Keep both inputs outside version control.

```bash
python scripts/paired.py "$SCRATCH"
python scripts/check_panel.py
python scripts/selection.py "$SCRATCH"
python scripts/render_paired.py
python -m unittest discover -s scripts -p 'test_*.py'
python -m unittest discover -s tests
```

All analyses ran on CPython 3.14 with the standard library. The fixed leaderboard was read as data. Each run must match agent, the unambiguous base name suffix, the task and budget. A cell also needs distinct run, seed and experiment IDs, the expected number of observations and agreement within 0.0051 point. The same complete round set must exist in every cell of a retained agent. Do not select among incompatible scores. The earlier [leaderboard check](../results/audit.json) contains the matching score digest. Individual cell matching and paired round resampling have different eligibility requirements.

Intervals use the equal-tail empirical order statistics with 2.5% removed from each side. The two labels on each comparison identify independent seed sets. For grouped draws the 2² possible ordered resamples and the 3³ possible ordered resamples give 108 equally weighted pairs. The panel checker independently reconstructs the exact distribution and verifies tie allocations. The weight threshold is the total probability transferred, equivalent to half the L1 distance between the original and modified distributions.

The 24 nested selections are a post-hoc check. Only the inner three bases choose tasks. In each outer split, full-task point regret is measured on its held-out base. Scoring uses the published percentage-point panel for this part. The primary leaderboard was used previously, so the procedure estimates sensitivity to selection using existing results.

## Frozen score inputs

Save [scores](https://posttrainbench.com/scores-v1.3.js) as `scores.js` and [index](https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/aa883c7ad5b0fda8e27c112ca2b97fdf0d03611d/viewer_data/index.json) as `index.json` in the scratch directory. The score reader parses one JSON object. The index supplies public run-level metadata. Full agent conversations and model files are unnecessary. For each agent, each cell must have distinct seed identifiers and distinct experiment groups. Run identifiers are checked separately in that cell.

The version of the published board matters. The [release history](https://posttrainbench.com/blog/posttrainbench-1-3/) documents evaluation changes. A different score is a failed reconciliation, with no inference about the cause. The eligible agents used the same release. The other cells remain available for deterministic subset studies using the published board.
