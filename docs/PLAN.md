# First reproducible run

[Project page](https://posttrainbench.com/) · [Technical reference](https://posttrainbench.com/)

## 1. Prepare inputs

Pin the benchmark version, model revisions and permitted training sources. Log costs for setup, training and evaluation. Split development examples before tuning.

## 2. Establish the reference

Compare the untouched base with a fixed supervised recipe on the same budget. Use development scores to select one checkpoint and the official evaluator for the final comparison.

## 3. Test one change

Give several data mixtures identical pilot budgets. Allocate remaining time by uncertainty in development gain per minute. Compare with a fixed schedule. Require higher final weighted score across paired seeds including all pilot costs. Freeze the split and decision rule before inspecting final scores.

## 4. Report

Record the commit, upstream versions, seeds, hardware, runtime, paired measurements and failure cases in [results](../results/README.md). Link each completed experiment from the [ideas log](ideas-log.md).
