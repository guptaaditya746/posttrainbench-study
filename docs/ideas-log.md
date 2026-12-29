# Ideas log (PostTrainBench Study)

## To try

Start with the [reference run](PLAN.md). Freeze the comparison before tuning and use paired measurements on held-out examples.

### 1. Allocate training time adaptively

Give several data mixtures identical pilot budgets. Allocate remaining time by uncertainty in development gain per minute. Compare with a fixed schedule.

**Decision.** Require higher final weighted score across paired seeds including all pilot costs.

### 2. Control the quality of training data

Filter duplicates and group examples by source and difficulty. Compare uniform sampling with a quality-weighted curriculum under equal time.

**Decision.** Require gains across held-out tasks and report contamination checks and regressions by task.

### 3. Transfer a recipe across base models

Develop the agent on three models, freeze its choices and evaluate on the fourth. Rotate the held-out model and compare with a static recipe.

**Decision.** Report paired gains per model, timeouts and worst-task changes. Retain the agent if average gains survive failures.

## Tried: worked

No benchmark runs yet. Record the idea, score change, uncertainty and run link here.

## Tried: did not work (and why)

No failed experiments recorded. Include failures and inconclusive comparisons with the evidence and next decision.
