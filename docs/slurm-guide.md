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
