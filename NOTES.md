# PostTrainBench Study · learning notes

## Research question

How should an agent spend a fixed post-training budget?

The benchmark gives agents a ten-hour limit on an H100 and evaluates four base models on weighted benchmarks (six weights in the v1.3 export; an earlier version had seven). The demo selects a checkpoint from synthetic development scores under a time cap.

## Follow one example

Read [the implementation](src/posttrainbench_study/baseline.py) alongside the [demo output](results/demo.json). The [tests](tests/test_baseline.py) exercise a known result and an invalid input.

```mermaid
flowchart LR
    A["Training checkpoints"] --> B["Budget filter"] --> C["Development selection"]
```

## What could make the result misleading?

Selecting checkpoints with test scores biases the final estimate. Reserve the test evaluator for the frozen selection.

## Reproduction

Compare the untouched base with a fixed supervised recipe on the same budget. Use development scores to select one checkpoint and the official evaluator for the final comparison.
