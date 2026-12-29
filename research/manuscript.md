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

## Run groups and transfer across base models

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

We compared the [versioned public leaderboard](https://posttrainbench.com/) with the [public run viewer](https://posttrainbench.com/traces/). The leaderboard version was v1.3. Only two agents passed the complete-run reconstruction test across four base models and six tasks. Those two agents completed 120 observed trials in total, so we limited uncertainty estimates to this preselected contrast. The organizer's [release notes](https://posttrainbench.com/blog/posttrainbench-1-3/) describe grader changes. Historical differences can have several causes. We retained the published scores for all 18 agents in panel stress tests.

For each matched task and base model we varied the trial draws within each agent. Resampling all tasks together within an experiment group preserved dependencies and produced a wider interval than independently resampling individual cells. Exact enumeration gave 3 nonpositive margins among 108 ordered group draws. These ranges condition on the samples and selected comparison. They cannot establish future win probabilities. The lead also depends on the panel. The leader won 53/63 nonempty task subsets, and its mean regret under base-model holdout was 0.0813 points.

A nested exploratory selector chose the same agent with a single task as with all six tasks in each outer fold. The chosen individual task varied between folds. With four bases and overlapping folds we lack the independent evidence required to cut evaluation costs. The study measures retrospective agent selection. Checkpoint selection and training interventions require fresh training logs and a separate experiment.

[Held-out results and uncertainty](../results/paired.md) · [Run audit](../results/paired.json) · [Panel selection](../results/selection.json) · [Reproduction](../docs/paired.md)
