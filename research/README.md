# Adaptive post-training

**Does adaptive allocation beat a fixed schedule?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

An agent allocates finite training time among data preparation, optimisation and evaluation. Cheap early scores may favour recipes with fast starts. [Read the reference](https://arxiv.org/abs/2603.08640)

Start with [the existing project entry point](../scripts/demo.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | fixed supervised schedule |
| Candidate | pilot-based training allocation |
| Outcome | weighted benchmark score (higher is better) |
| Independent unit | base model |
| Development grid | pilot fraction · 0.1, 0.2, 0.3 |

Use development evaluations to allocate time. Freeze on separate pilot models and account for all trials within the budget.

**Source fields.** model revision, seed, recipe, elapsed time, task scores and timeout status. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Use the versioned benchmark weights for the task scores. Average paired seeds within each base model and include failed attempts under the declared timeout rule.

**What could produce a misleading win?** Four official base models give very little independent evidence. Show each model separately and treat intervals as descriptive.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
