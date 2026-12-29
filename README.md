# PostTrainBench Study

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**How should an agent spend a fixed post-training budget?**

The benchmark gives agents a ten-hour limit on an H100 and evaluates four base models across seven weighted benchmarks. The demo selects a checkpoint from synthetic development scores under a time cap.

**Status** · CPU demonstration with synthetic inputs. Official evaluation pending.

## Quick start

Use Python 3.11 or newer from the repository root. The demo and tests use the standard library.

```bash
python scripts/demo.py
python -m unittest discover -s tests -v
```

The demo prints JSON. The [saved example](results/demo.json) is reproducible without a GPU or a dataset download.

## First experiment

Pin the benchmark version, model revisions and permitted training sources. Log costs for setup, training and evaluation. Split development examples before tuning.

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Learning notes](NOTES.md) · [Results](results/README.md)

[Project page](https://posttrainbench.com/) · [Technical reference](https://posttrainbench.com/)
