# Does the leaderboard winner transfer?

In four leave-one-base-out comparisons the same leader emerged from each three-model panel and ranked first on 3 of the four held-out models. The reconstructed lead over the runner-up was 1.2961 points. Treating whole experiment groups as the sampling unit produces a range that includes a reversal.

![Observed lead under two resampling schemes](../docs/figures/paired.svg)

## Run matching

The public viewer and score export agree on 234 of 432 cells across 18 agents. We excluded 183 cells for different scores, 13 with missing accuracy and 2 with the wrong run count. The only agents matching all 24 means and complete rounds were **gpt-6.3-astra** and **opus-5.6-max**. Their observed trial counts were 2 and 3 per cell. All retained rows carry the same judge version as the score export. Cell mismatches can reflect a scoring revision or the inclusion rules. Each rejected cell is listed in [the audit](paired.json).

The weighted gap reconstructed from rounded cells is 1.295798. The independently reconstructed gap is 1.296074. The leader beats the runner-up in 13 of 24 cells. Experiment identifiers differ across the two agents, so the comparisons share tasks and base models, with independently drawn trials for each agent.

## Dependence matters

| Resampling unit | Central 95% range, points | Fraction at or below zero |
|---|---:|---:|
| Within each matched cell | [+0.4214, +2.1687] | 0.175% |
| Complete experiment groups | [-0.1484, +2.5798] | 2.710% |

Of the 108 equally likely ordered bootstrap draws at group level, 3 gave a nonpositive aggregate difference. In the six individual cross-round comparisons, the observed margin ranged from -0.404 to +2.836. Those contrasts reuse rounds. Resampling frequencies describe the observed data conditional on a chosen pair and fixed tasks. Selection from the same leaderboard and the small number of rounds preclude a population-level claim.

## Selecting an agent on three base models

| Held-out base | Selected | Winner on held-out base | Rank | Cost of selection (points) |
|---|---|---|---:|---:|
| Qwen3-1.7B-Base | gpt-6.3-astra | gpt-6.3-astra | 1 | 0.0000 |
| Qwen3-4B-Base | gpt-6.3-astra | gpt-6.3-astra | 1 | 0.0000 |
| SmolLM3-3B-Base | gpt-6.3-astra | opus-5.5-max | 2 | 0.3252 |
| gemma-3-4b-pt | gpt-6.3-astra | gpt-6.3-astra | 1 | 0.0000 |

Mean regret was 0.0813 points. Regret compares the selected agent with the best of all 18 on the held-out base. The runner-up on the full board can differ from the agent that wins a particular holdout.

## Which changes matter?

The leader finished first on 53 of 63 nonempty task subsets with the original relative weights retained. At five tasks it won every panel. The closest rival under weight transfers was opus-5.5-max. Moving 28.845 percentage points of total task weight could bring that rival level. The greedy calculation moves each unit from the largest remaining advantage to the smallest, which removes the most lead per unit. The [full allocation](paired.json) includes a feasible tie for every reachable competitor.

| Tasks retained | Panels | Leader wins | Lowest margin against runner-up |
|---:|---:|---:|---:|
| 1 | 6 | 3 | -1.500 |
| 2 | 15 | 12 | -0.919 |
| 3 | 20 | 17 | -0.175 |
| 4 | 15 | 14 | +0.351 |
| 5 | 6 | 6 | +0.852 |
| 6 | 1 | 1 | +1.296 |

## Exploratory selection with smaller panels

Inside each outer split, choose the task subset minimizing average regret on three inner holdouts. For each inner fold, select on two bases and evaluate on the third using all tasks. Break equal panel losses by lexicographic task order. Then select on the three outer training bases using the chosen subset and measure full-task regret on the last base. The fixed-panel column averages regret across all same-size subsets. The four outer folds share data and the task costs vary.

| Tasks available | Mean nested regret | Mean fixed-panel regret | Worst nested regret | Held-out wins / 4 |
|---:|---:|---:|---:|---:|
| 1 | 0.0813 | 1.0466 | 0.3252 | 3/4 |
| 2 | 0.0813 | 0.8772 | 0.3252 | 3/4 |
| 3 | 0.0813 | 0.6979 | 0.3252 | 3/4 |
| 4 | 0.0813 | 0.3238 | 0.3252 | 3/4 |
| 5 | 0.0813 | 0.0813 | 0.3252 | 3/4 |
| 6 | 0.0813 | 0.0813 | 0.3252 | 3/4 |

### Which single task did the inner folds select?

| Held-out base | Selected task | Selected agent | Regret |
|---|---|---|---:|
| Qwen3-1.7B-Base | gpqamain | gpt-6.3-astra | 0.0000 |
| Qwen3-4B-Base | aime2025 | gpt-6.3-astra | 0.0000 |
| SmolLM3-3B-Base | aime2025 | gpt-6.3-astra | 0.3252 |
| gemma-3-4b-pt | humaneval | gpt-6.3-astra | 0.0000 |

The inner folds selected different single tasks, but each chose the same agent as the full panel in the corresponding outer fold. This is a retrospective stability check. Evaluating fewer tasks has different costs across benchmarks, and the same base family or dataset may appear in several folds.

[Individual nested decisions](selection.json) · [Enumeration](panel.json) · [Run audit](paired.json) · [Methods](../docs/paired.md)
