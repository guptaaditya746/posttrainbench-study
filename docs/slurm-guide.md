# posttrainbench-study on Slurm

Stage one authorized base model once. Load one adapter at a time. Reserve memory for evaluation and include setup and recovery time in the budget.

## Before starting

Use the assigned job only. Verify the step cgroup, node, remaining time with squeue and visible MIG profile before CUDA initialization. This campaign has one A100 3g.20gb, 32 CPUs and 64 GiB. Stop experiments 20 minutes before expiry. Use one named step for the run, with bounded parallelism inside it. Avoid overlap with other steps. Never detach workers.

Stage the interpreter, environment, code and immutable inputs serially into a private directory on node-local /var/tmp or /tmp. Check space, hashes and resolved links. Consult ~/hf_hub_cache and ~/.cache/huggingface first. Set HF_HOME, UV_CACHE_DIR, PIP_CACHE_DIR, TMPDIR, WANDB_DIR and compiler caches locally. Keep SQLite, locks and queues local. Avoid concurrent uv invocations. Start with one process and 1–3 examples. Cap OMP, MKL, OpenBLAS and torch threads per process and disable tokenizer parallelism. Increase workers only after measuring throughput and disk health.

## Run and recover

Record commit, input hashes, seeds, job.step, node, worker counts, limits, timestamps, status, log and checkpoint paths in local runs/jobs.jsonl. Use a single owner for logs. Bound all stages by the remaining budget. Save completed IDs and atomic checkpoints with optimizer, RNG and configuration hash. Resume only matching runs. Log failed attempts and cap retries. Use offline tracking only.

One copier should publish consolidated progress every 30 seconds and at exit using temporary names and verified renames. Monitor squeue, sstat, sacct and nvidia-smi at low frequency. Pause new work if copies fall 90 seconds behind or five workers remain in D state across three checks. A timeout cannot clear blocked kernel I/O. Avoid further probes on a hung mount. Report node, time and step to admins for stack capture.

## Stop

On EXIT, INT or TERM stop dispatch, save completed work, terminate the owned worker tree, wait briefly, kill only surviving owned workers and reap children. Cancel only a step created by this run. Check step accounting, worker exit, GPU memory release and durable copies before removing private scratch. Preserve the enclosing interactive job. Commit only reviewed source and aggregates.

## Local entry point

From a private node-local checkout inside a dedicated existing Slurm step with at least two CPUs, set LOCAL_PYTHON to the absolute staged interpreter path. Start with `bash scripts/allocated.sh scripts/demo.py`. Supply the study script and its arguments in the same position for a measured run. Inspect runs/jobs.jsonl and the named log. The wrapper uses GNU timeout to contain a foreground process group. Checkpoint support depends on the selected script. The operator owns the single verified copier described above.

## Fit for this allocation

Rank 6 of eight for expected research value within the current budget. Public scores support inexpensive metric checks. Full post-training trials exceed the available device and time budget.

The scheduler reported a single six-hour step. Local staging used a private tmpfs directory, an existing Torch 2.4.0 CUDA 12.4 environment and a two-thread default. Allow space for both scratch and resident memory on tmpfs. The first Torch import needed torchgen and functorch added to staging. Keep those with the interpreter. Revalidate CUDA visibility and current storage for each run.

For optional aggregate logging, use a staged wandb 0.26 environment and run `python scripts/offline_metrics.py results/FILE.json` against a reviewed JSON file. Keep WANDB_DIR, WANDB_DATA_DIR, WANDB_CONFIG_DIR and WANDB_CACHE_DIR local. The exporter reads completed measurements and records numeric fields offline. Keep the tracking store private.

## Run groups and transfer across base models

This local study ran in an existing Slurm step with one CPU worker in each of two repositories. Both wrappers capped thread pools at two. The staged CPython 3.14 interpreter used the system standard library and local tmpfs for requests, logs, results and caches. No CUDA context was needed. Use the existing scripts/allocated.sh wrapper with the study command, check its job log, then copy only the verified aggregates and logs through one owner.
