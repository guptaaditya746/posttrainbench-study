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

## Sensitivity to task weights

Recomputed 18 published v1.3 aggregates from four base models and six task weights. The largest absolute discrepancy was 0.005033 points. Omitting one task at a time changed the winner in 0 of six comparisons. This is a secondary analysis of the organizers’ results.

Compare the ordering under paired run resampling when run-level data are available. Aggregate means cannot identify the effect of adaptive training schedules.

## Run groups and transfer across base models

**The leaderboard winner transferred to three of four held-out base models.** On SmolLM3-3B-Base, opus-5.5-max beat gpt-6.3-astra by 0.325 points. Across the full panel, gpt-6.3-astra led opus-5.6-max by 1.296 points. Resampling complete experiment groups gave a central 95% range of **-0.148 to +2.580 points**. There are only two observed rounds for the leader and three for the runner-up.

Obtain version-matched repeated scores for additional agents before reporting rank uncertainty beyond the leading pair.
