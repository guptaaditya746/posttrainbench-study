# Interview prep: is the PostTrainBench winner really the winner?

**How to use this page.** Read a question, answer it out loud in under 90 seconds, then open the model answer.
Interviewers ask "why?" next, so practise the reason, not only the fact.

> **Read this first.** This is a **secondary analysis of published numbers**. I took the public v1.3 leaderboard
> and its public run index, recomputed the scores and tested how stable the ranking is. **No model was trained**
> and no benchmark was run. The agents' names are the leaderboard's labels. Nothing here is my own leaderboard score.

Words used below:
- **Agent**: an AI system that is given a base model and a fixed compute budget and must post-train it.
- **Cell**: one agent on one base model on one task. The leaderboard averages cells with fixed task weights.
- **Round** (run group): one complete repeat of an agent over all cells. The same round touches many cells.
- **Bootstrap**: draw the data again with replacement many times and see how much the result moves.
- **Regret**: how many points you lose by picking agent A when the best agent on that test was B.

## Whole project in one picture

```mermaid
flowchart LR
    A["Data<br/>public v1.3 board<br/>18 agents, 6 tasks, 4 base models"] --> B["Recompute<br/>17 of 18 averages match<br/>largest gap 0.005 points"]
    B --> C["Stability tests<br/>leave one task out: winner kept 6 of 6<br/>hold out a base model: 3 of 4"]
    C --> D["Top-two gap<br/>1.296 points"]
    D --> E["Resample whole rounds<br/>95% range -0.148 to +2.580<br/>includes zero: not proven"]
    E --> F["Lesson<br/>a stable rank is not<br/>a proven gap"]
```

## 60-second pitch

> I studied a public leaderboard where AI agents post-train small base models under a fixed compute budget. I did not
> train anything. I asked: can I trust the ranking? First I rebuilt the scores from the per-task numbers. 17 of 18
> agents matched to two decimals. Then I stress-tested the winner. It stayed first when I left out any one of 6 tasks,
> and it was first on 3 of 4 held-out base models. Its lead over number two was 1.296 points. But each agent has only
> two or three repeated rounds, and one round affects many cells at once. So I resampled whole rounds, not single
> cells. The 95% range became -0.148 to +2.580 points. It includes zero, so the gap is not proven. My main lesson: a
> ranking can look stable and still rest on very little repeated evidence.

## Likely interview questions

1. Why did you recompute the leaderboard before analysing it?
   > *your answer*

   <details><summary>Model answer</summary>

   If I cannot rebuild a number from its parts, I do not understand how it was made, and any analysis on top may be
   wrong. I averaged each task over the 4 base models and took the weighted sum. 17 of 18 agents matched the published
   average to two decimals. The largest difference was 0.005 points (40.725 versus 40.72), which looks like rounding.

   </details>

2. What is a leave-one-task-out test, and what did it show?
   > *your answer*

   <details><summary>Model answer</summary>

   Drop one task, rescale the other weights so they sum to one again, and recompute every agent's score. If one task
   carries the whole result, the winner changes. Here gpt-6.3-astra stayed first in 6 of 6 cases. The closest case was
   without gpqamain, where it led opus-5.6-max by 0.85 points.

   </details>

3. *(limit)* So is the ranking stable for any set of tasks?
   > *your answer*

   <details><summary>Model answer</summary>

   No. Leaving out one task is a mild test. I also tried all 63 non-empty task subsets. The leader won 53 of them. With
   a single task it won only 3 of 6, and its worst margin there was -1.500 points. With 5 tasks it won all 6. So the
   result depends on using a broad task panel; a different benchmark design could crown a different agent.

   </details>

4. What does a bootstrap 95% range mean in plain words?
   > *your answer*

   <details><summary>Model answer</summary>

   I redraw the observed runs with replacement 20,000 times and recompute the gap each time. The middle 95% of those
   gaps is the range. It shows how much the gap could move if the same agents were run again in a similar way. It is
   not a guarantee: it only uses the variation that is in the data, and here there is very little.

   </details>

5. Why resample whole rounds instead of single cells?
   > *your answer*

   <details><summary>Model answer</summary>

   One round of an agent produces scores on all 24 cells at once. A good or bad round moves many cells together. If
   you resample cells one by one, these moves cancel out and the range looks too narrow. Treating cells as independent
   gave +0.421 to +2.169 points. Resampling whole rounds gave -0.148 to +2.580. The unit you resample must be the unit
   that was really repeated.

   </details>

6. *(failure)* Is gpt-6.3-astra proven to be better than opus-5.6-max?
   > *your answer*

   <details><summary>Model answer</summary>

   Not proven. The range -0.148 to +2.580 includes zero. With 2 rounds for the leader and 3 for the runner-up there are
   only 108 possible ordered resamples, and 3 of them give a gap of zero or less. The individual round-against-round
   gaps ranged from -0.404 to +2.836. The honest summary is "probably ahead, not shown".

   </details>

7. Why could you not pair the two agents run by run?
   > *your answer*

   <details><summary>Model answer</summary>

   Pairing needs a shared source of variation, for example the same seed or the same experiment for both arms. Here
   the two agents have different seed and experiment IDs, so round 1 of one agent has nothing to do with round 1 of the
   other. So I resampled each agent's rounds separately. The cells do share tasks and base models: the leader beat the
   runner-up in only 13 of 24 cells.

   </details>

8. *(failure)* Why did the run-level analysis use only 2 of 18 agents?
   > *your answer*

   <details><summary>Model answer</summary>

   I required every run in the public index to match the published cell score. Only 234 of 432 cells matched: 183
   had different scores, 13 had missing accuracy and 2 had the wrong number of runs. Only gpt-6.3-astra and
   opus-5.6-max matched all 24 cells. I did not guess or fill in the rest, because mixing scores from different
   scoring versions would compare unlike things.

   </details>

9. What is a held-out base model test, and what did it show?
   > *your answer*

   <details><summary>Model answer</summary>

   Pick the best agent using 3 base models, then check it on the 4th, which it never saw. Repeat for each of the 4.
   The same agent was picked each time and was first on 3 of 4 held-out models. On SmolLM3-3B-Base opus-5.5-max was
   best, so the pick cost 0.325 points. Mean regret over the 4 was 0.0813 points.

   </details>

10. Why measure regret instead of only "did the winner win"?
    > *your answer*

    <details><summary>Model answer</summary>

    Win or lose throws away the size. Losing by 0.325 points is very different from losing by many points. Regret says what
    the wrong choice actually cost on the held-out case. It also compares with the best of all 18 agents, not just the
    runner-up, because a third agent can win one particular base model.

    </details>

11. *(limit)* What are the limits of a bootstrap with so few rounds?
    > *your answer*

    <details><summary>Model answer</summary>

    With 2 and 3 rounds there are only 108 possible ordered outcomes, so the "distribution" is a small set of points.
    The 2.5% and 97.5% cut-offs land on one of these few values. I checked the 20,000 random draws against the exact
    enumeration: 2.710% of draws were zero or less, exactly it is 3 of 108. Also, I picked this pair because they lead
    the same board, so the analysis is conditional on that choice.

    </details>

12. Could a smaller task panel choose the same agent?
    > *your answer*

    <details><summary>Model answer</summary>

    In a nested test, inner folds picked a task subset using only the training base models. Even with one chosen task,
    mean regret stayed at 0.0813 points, while a random single task averaged 1.0466. So choosing the panel carefully
    mattered. But this is post-hoc: it reuses a board I had already studied, and the 4 outer folds share data.

    </details>

13. How much would the task weights need to change to flip the winner?
    > *your answer*

    <details><summary>Model answer</summary>

    I computed the smallest shift of weight between tasks that makes a rival tie. The closest rival was opus-5.5-max:
    moving 28.845 percentage points of total weight would tie it. For opus-5.6-max it was 31.532. So the ranking does
    not depend on a tiny weight choice, even though the gap itself is not proven.

    </details>

14. What would you do next, and what would change your mind?
    > *your answer*

    <details><summary>Model answer</summary>

    Get more repeated rounds per agent, from the same scoring version, and more agents that pass the run matching. If a
    larger set of rounds gave a whole-round range above zero, I would call the gap real. If the leader lost on more
    held-out base models, I would stop calling it a general winner. A real study would also train a model myself, which
    this repo did not do.

    </details>

## Bugs to find

Each snippet is adapted from this repo's code (`scripts/audit.py`, `scripts/paired.py`). **All bugs were planted for
practice**; the real scripts do not have them.

**1. Leave one task out.** Hint: what do the remaining weights add up to?

```python
weights = data["benchmarkWeights"]           # sum to 1
per_task = {k: mean(rows[m][k]["value"] for m in models) for k in weights}
score = sum(per_task[k] * w for k, w in weights.items())
without = {k: score - per_task[k] * w for k, w in weights.items()}
```

<details><summary>Answer</summary>

After dropping task `k`, the other weights sum to `1 - w`, not 1, so every "without" score is too small. Fun detail:
the winner per left-out task does not change, because all agents are divided by the same number. But the "range when
one task is left out" no longer sits on the same scale as the full score. Fix: `(score - per_task[k]*w) / (1 - w)`.

</details>

**2. Comparing rounds.** Hint: the leader has 2 rounds and the runner-up 3. Are round 1 and round 1 related?

```python
x = grouped_scores(first, weights)    # e.g. [46.9, 46.3]
y = grouped_scores(second, weights)   # e.g. [44.0, 45.1, 46.7]
gaps = [a - b for a, b in zip(x, y)]
print(statistics.mean(gaps))
```

<details><summary>Answer</summary>

`zip` pairs rounds that have nothing in common (different seeds and experiments) and silently drops the runner-up's
third round. It is a fake paired comparison. The real code takes every combination with
`itertools.product(x, y)`, and resamples each agent's rounds separately.

</details>

**3. Held-out base model.** Hint: what may the selection step see?

```python
for m in models:
    train = order(models, tasks)        # rank agents to pick one
    test = order([m], tasks)
    pick = train[0][1]
    regret = test[0][0] - score(pick, [m], tasks)
```

<details><summary>Answer</summary>

The pick is made on all 4 base models, including the held-out one `m`. That is test data used for selection, so
regret is biased toward zero. Fix: `order([v for v in models if v != m], tasks)`.

</details>

**4. A suspiciously tight interval.** Hint: how many different values can `gaps` hold?

```python
gaps = []
for _ in range(draws):
    rng = random.Random(529)
    gaps.append(rng.choice(left) - rng.choice(right))
gaps.sort()
interval = [gaps[draws // 40], gaps[draws - 1 - draws // 40]]
```

<details><summary>Answer</summary>

The random generator is re-created with the same seed inside the loop, so every draw is identical. The interval has
zero width, which looks like perfect certainty. Create the generator once, before the loop.

</details>

## CV bullet points

- Reproduced a public post-training leaderboard (v1.3: 18 agents, 6 tasks, 4 base models) from its per-task scores;
  17 of 18 averages matched to two decimals, largest gap 0.005 points (secondary analysis; no model trained).
- Tested ranking stability: the winner stayed first with any one of 6 tasks left out and on 3 of 4 held-out base
  models (mean regret 0.0813 points), but won only 53 of 63 task subsets.
- Showed the top-two gap of 1.296 points is not proven: resampling whole run groups (2 and 3 rounds) gave a 95% range
  of -0.148 to +2.580 points, versus +0.421 to +2.169 when cells were treated as independent.

## Be ready for these follow-ups

- *"Is this result good?"* It is a careful audit, not a new model. The useful finding is negative: the published lead
  is not proven by the repeated runs that exist.
- *"What was your part?"* I worked with an AI assistant on code and writing. A decision I made: to require every
  run to match the published cell before using it, even though only 2 agents survived. The reason: a bigger analysis
  on mismatched scores would have looked more complete but compared different scoring versions.
- *"Why not just use a t-test?"* With 2 and 3 rounds a t-test leans heavily on a normal-distribution assumption I
  cannot check. Enumerating all 108 round resamples shows exactly what the data allow.
- *"You didn't train anything. Why is this ML engineering?"* Choosing a model or agent from a leaderboard is a real
  engineering decision. Knowing when a ranking is trustworthy saves wasted training runs.

## Where every number comes from

| Number | Meaning | Source |
|---|---|---|
| v1.3 | leaderboard version | `audit.json -> version` |
| 18 | agents on the board | `audit.json -> agents` (count of keys) |
| 6 | tasks | `audit.json -> omit_one` (count of keys) |
| 4 | base models | `paired.json -> base_holdout` (count of keys) |
| 17 of 18 | agents whose recomputed average rounds to the published one | `audit.json -> agents -> * -> recomputed` vs `published` |
| 0.005 | largest absolute difference | `audit.json -> max_error` (0.00503) |
| 40.725 / 40.72 | the one non-matching agent | `audit.json -> agents -> gemini-4-neon-xhigh -> recomputed / published` |
| 6 of 6 | left-out tasks where the winner stayed first | `audit.json -> omit_one` (all = `winner`) |
| 0.85 | lead without gpqamain | `audit.json -> agents -> gpt-6.3-astra / opus-5.6-max -> without -> gpqamain` (difference 0.852) |
| 1.296 | top-two gap | `paired.json -> paired -> published_gap` (1.29580) |
| 3 of 4 | held-out base models where the pick ranked first | `paired.json -> base_holdout -> * -> test_rank`; `panel.json -> base_wins` |
| 0.325 | regret on SmolLM3-3B-Base | `paired.json -> base_holdout -> SmolLM3-3B-Base -> regret` |
| 0.0813 | mean regret over held-out bases | `panel.json -> mean_regret` |
| -0.148 to +2.580 | 95% range, whole rounds resampled | `paired.json -> paired -> grouped -> interval` |
| +0.421 to +2.169 | 95% range, cells resampled independently | `paired.json -> paired -> cell -> interval` |
| 2 / 3 | rounds for leader / runner-up | `paired.json -> agents -> gpt-6.3-astra / opus-5.6-max -> n` |
| 63 | non-empty task subsets | `paired.json -> subsets` (count) |
| 53 | subsets won by the leader | `panel.json -> task_wins` |
| 3 of 6 / -1.500 | single-task panels won / lowest margin | `panel.json -> by_size -> 1 -> winners -> gpt-6.3-astra / count / min_gap` |
| 6 of 6 | five-task panels won | `panel.json -> by_size -> 5 -> winners -> gpt-6.3-astra / count` |
| 20,000 | bootstrap draws | `paired.json -> paired -> draws` |
| 24 | cells per agent (4 bases x 6 tasks) | `paired.json -> paired -> cells` (count); `agents -> * -> counts -> matched` = 24 for the pair |
| 108 | possible ordered whole-round resamples | `paired.json -> paired -> group_support`; `panel.json -> total` |
| 3 | of those with gap zero or less | `panel.json -> nonpositive` |
| 2.710% | random draws with gap zero or less | `paired.json -> paired -> grouped -> nonpositive` (0.0271) |
| 46.9, 46.3 / 44.0, 45.1, 46.7 | round scores used as examples in bug 2 (rounded to one decimal) | `paired.json -> paired -> rounds` |
| -0.404 to +2.836 | round-against-round gaps | `paired.json -> paired -> cross_gaps` min / max |
| 13 of 24 | cells where the leader beat the runner-up | `panel.json -> paired_wins` |
| 234 of 432 | run-matched cells (18 agents x 24) | sum of `paired.json -> agents -> * -> counts -> matched` |
| 183 / 13 / 2 | cells with different score / missing accuracy / wrong run count | sum of `counts -> different / missing / count` |
| 1.0466 | mean regret of a fixed single-task panel | `selection.json -> budget 1 -> fixed_panel_mean` (mean over 4 folds) |
| 28.845 | weight (percentage points) to move for opus-5.5-max to tie | `paired.json -> rivals -> opus-5.5-max -> tie -> mass` (0.28845) |
| 31.532 | same for opus-5.6-max | `paired.json -> rivals -> opus-5.6-max -> tie -> mass` |
