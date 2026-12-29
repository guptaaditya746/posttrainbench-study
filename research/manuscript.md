# Adaptive post-training — working manuscript

## Abstract

An agent allocates finite training time among data preparation, optimisation and evaluation. Cheap early scores may favour recipes with fast starts. We propose a paired study of pilot-based training allocation against fixed supervised schedule. The primary question is whether the change improves weighted benchmark score on unseen groups.

## Methods

Use development evaluations to allocate time. Freeze on separate pilot models and account for all trials within the budget. The proposed search varies pilot fraction over 0.1, 0.2, 0.3. We select the best mean development gain, resolving ties by the listed order. Each base model contributes equally to the exploratory estimate.

Use the versioned benchmark weights for the task scores. Average paired seeds within each base model and include failed attempts under the declared timeout rule.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| weighted benchmark score | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Four official base models give very little independent evidence. Show each model separately and treat intervals as descriptive. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[PostTrainBench](https://arxiv.org/abs/2603.08640)

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

Compare the ordering under paired run resampling when run-level data are available. Aggregate means cannot identify the effect of adaptive training schedules.
