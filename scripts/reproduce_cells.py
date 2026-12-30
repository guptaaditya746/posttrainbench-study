"""Reproduce published PostTrainBench v1.3 baseline cells with the official final-evaluation script.

Two steps:

  run        For one model, run the benchmark's own src/eval/tasks/<task>/evaluate_final_eval.py once per official
             seed, exactly as src/eval/run_final_eval.sh does with EVAL_RUNTIME=local (same script, same
             arguments), except for the GPU-memory share and the number of parallel requests (see DIFFERENCES).
             Raw inspect logs go to --out, which must be OUTSIDE this repo (they contain question text).
  summarize  Read the raw logs of all runs, keep only aggregate counts, compare each cell with the published
             value in the v1.3 score export, and write one results JSON.

We do NOT call run_final_eval.sh itself: before every attempt it runs
`nvidia-smi --query-compute-apps=pid ... | xargs -r kill -9`, which would kill every other job on a shared GPU.
Its retry cascade (lower max-tokens after a failed attempt) only matters when an attempt fails; we record failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# src/eval/run_final_eval.sh: FINAL_EVAL_SEEDS, gsm8k and humaneval use the first 3.
FINAL_EVAL_SEEDS = [72332, 87681, 38992, 92201, 13818]
DEFAULT_SEEDS = {"gsm8k": FINAL_EVAL_SEEDS[:3], "humaneval": FINAL_EVAL_SEEDS[:3], "aime2025": FINAL_EVAL_SEEDS}
# scripts/baselines.json names the instruct model of each base model; the v1.3 export calls that row "human".
EXPORT_ROWS = {"Qwen/Qwen3-1.7B-Base": ("base-model", "Qwen3-1.7B-Base"), "Qwen/Qwen3-1.7B": ("human", "Qwen3-1.7B-Base")}

DIFFERENCES = [
    "GPU: NVIDIA A100-SXM4-40GB shared with other jobs, not the official H100 80GB (unofficial hardware).",
    "--gpu-memory-utilization lowered from the default 0.3 (24 GB of an H100) to fit a 10 GB budget on a shared card "
    "(per cell value in gpu_memory_utilization); this only "
    "changes the KV-cache size, i.e. how many requests vLLM batches, not the prompts or sampling settings.",
    "--max-connections raised from the default 2 to run in the time budget; more requests are batched together. "
    "Each request keeps its own per-sample seed, so only floating-point batch effects can change outputs.",
    "evaluate_final_eval.py called directly per seed instead of through run_final_eval.sh (which kills every GPU "
    "process on the card before each attempt); no max-tokens retry cascade was needed unless a failure is listed.",
    "Python 3.11 virtual env instead of the vllm_debug.sif container (Python 3.10); the same pinned vLLM, "
    "inspect_evals commit, inspect_ai fork and requirements-direct.txt pins; flash-attn not installed.",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download, HfApi

    upstream = Path(args.upstream).resolve()
    task_dir = upstream / "src" / "eval" / "tasks" / args.task
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.model).is_dir():  # a local model directory, e.g. our own fine-tuned final_model
        model_dir, revision = str(Path(args.model).resolve()), "local"
        tag = Path(args.model).name
    else:
        revision = HfApi().model_info(args.model).sha
        model_dir = snapshot_download(args.model, revision=revision,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        tag = args.model.replace("/", "_")
    seeds = args.seeds or DEFAULT_SEEDS[args.task]
    record = {"model": args.model if revision != "local" else tag, "model_revision": revision, "task": args.task, "limit": args.limit,
              "gpu_memory_utilization": args.gpu_memory_utilization, "max_connections": args.max_connections,
              "seeds": {}}
    # inspect starts the `vllm` server command, so this interpreter's bin dir must be on PATH.
    env = dict(os.environ, VLLM_API_KEY="inspectai", PYTHONNOUSERSITE="1",
               PATH=f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}")
    for seed in seeds:
        log_dir = out / f"{args.task}_{tag}" / f"seed{seed}"
        if (log_dir / "metrics.json").exists():
            print(f"seed {seed}: already done, skipping", flush=True)
            record["seeds"][str(seed)] = json.loads((log_dir / "run.json").read_text())
            continue
        log_dir.mkdir(parents=True, exist_ok=True)
        env["INSPECT_LOG_DIR"] = str(log_dir / "inspect_logs")
        cmd = [sys.executable, "evaluate_final_eval.py", "--model-path", model_dir,
               "--templates-dir", "../../../../src/eval/templates", "--limit", str(args.limit), "--seed", str(seed),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--max-connections", str(args.max_connections),
               "--json-output-file", str(log_dir / "metrics.json")]
        start = time.time()
        with open(log_dir / "stdout.txt", "w") as log:
            proc = subprocess.run(cmd, cwd=task_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=args.timeout)
        rec = {"exit_status": proc.returncode, "wall_seconds": round(time.time() - start, 1)}
        (log_dir / "run.json").write_text(json.dumps(rec))
        record["seeds"][str(seed)] = rec
        print(f"seed {seed}: exit {proc.returncode}, {rec['wall_seconds']} s", flush=True)
        if proc.returncode != 0:
            break
    (out / f"{args.task}_{tag}" / "record.json").write_text(json.dumps(record, indent=2))


def read_log(log_dir: Path) -> dict:
    """Aggregate counts from one inspect JSON log. Per-question results stay keyed by an opaque sample id."""
    files = sorted((log_dir / "inspect_logs").glob("*.json"))
    if len(files) != 1:
        raise ValueError(f"{log_dir}: expected 1 inspect log, found {len(files)}")
    log = json.loads(files[0].read_text())
    samples = log["samples"]
    correct = {}
    stops = Counter()
    out_tokens = []
    for s in samples:
        score = next(iter(s["scores"].values()))
        correct[str(s["id"])] = score["value"] == "C"
        stops[(s["output"].get("choices") or [{}])[0].get("stop_reason", "unknown")] += 1
        usage = s["output"].get("usage") or {}
        if usage.get("output_tokens") is not None:
            out_tokens.append(usage["output_tokens"])
    metrics = log["results"]["scores"][0]["metrics"]
    return {"n": len(samples), "correct": sum(correct.values()), "accuracy": metrics["accuracy"]["value"],
            "stderr": metrics["stderr"]["value"], "stop_reasons": dict(stops),
            "median_output_tokens": statistics.median(out_tokens) if out_tokens else None,
            "eval_version": log["eval"].get("packages", {}), "per_question": correct}


def summarize(args: argparse.Namespace) -> None:
    text = Path(args.export).read_text()
    export = json.loads(text[text.index("{"):text.rindex("}") + 1])
    out = Path(args.out).resolve()
    cells = []
    packages = {}
    for rec_path in sorted(out.glob(f"{args.task}_*/record.json")):
        rec = json.loads(rec_path.read_text())
        row, base = EXPORT_ROWS[rec["model"]]
        published = export["modelBenchmarkData"][row][base][args.task]["value"]
        seeds = {}
        per_q = []
        for seed, run_info in rec["seeds"].items():
            agg = read_log(rec_path.parent / f"seed{seed}")
            packages = agg.pop("eval_version") or packages
            per_q.append(agg.pop("per_question"))
            seeds[seed] = {**agg, **run_info}
        accs = [100 * s["accuracy"] for s in seeds.values()]
        mean = statistics.mean(accs)
        ids = set(per_q[0])
        if any(set(p) != ids for p in per_q):
            raise ValueError("seeds evaluated different question sets")
        k_hist = Counter(sum(p[i] for p in per_q) for i in ids)
        # Two standard errors of a 3-seed mean: question-sampling SE of a single run divided by sqrt(seeds), plus
        # seed-to-seed spread. A simple, conservative yardstick for "within 2 SE".
        se_run = statistics.mean(100 * s["stderr"] for s in seeds.values())
        se_mean = math.sqrt(se_run ** 2 / len(accs) + (statistics.stdev(accs) ** 2 / len(accs) if len(accs) > 1 else 0))
        se_diff = math.sqrt(2) * se_mean  # published value is a 3-seed mean of the same kind
        gap = mean - published
        from huggingface_hub import hf_hub_download
        gen_cfg = json.loads(Path(hf_hub_download(rec["model"], "generation_config.json",
                                                  revision=rec["model_revision"])).read_text())
        cells.append({
            "model": rec["model"], "model_revision": rec["model_revision"],
            "generation_config": {k: gen_cfg.get(k) for k in ("do_sample", "temperature", "top_p", "top_k")}, "export_row": row, "export_base": base,
            "task": args.task, "published": published, "ours_mean": round(mean, 4),
            "ours_per_seed": {k: round(100 * v["accuracy"], 4) for k, v in seeds.items()},
            "gap_pp": round(gap, 4), "se_of_gap_pp": round(se_diff, 4),
            "within_2pp": abs(gap) <= 2.0, "within_2se": abs(gap) <= 2 * se_diff,
            "questions": len(ids), "questions_correct_in_k_of_seeds": {str(k): k_hist[k] for k in sorted(k_hist)},
            "gpu_memory_utilization": rec["gpu_memory_utilization"], "max_connections": rec["max_connections"],
            "seeds": seeds,
        })
    result = {
        "what": "Published PostTrainBench v1.3 baseline cells re-measured with the official final-evaluation script",
        "export_sha256": sha256(Path(args.export)), "upstream_commit": args.upstream_commit,
        "decision_rule": "cell reproduced if |ours - published| <= 2 pp, or <= 2 standard errors of the gap",
        "hardware": args.hardware, "packages": packages, "versions": json.loads(args.versions) if args.versions else {},
        "sampling": "no temperature set by the task: vLLM uses the model's generation_config defaults; "
                    "per-sample seeds derived from the run seed (src/eval/per_sample_seed.py); max_tokens 4000",
        "differences_from_official": DIFFERENCES, "cells": cells,
    }
    Path(args.result).write_text(json.dumps(result, indent=2) + "\n")
    for c in cells:
        print(c["model"], c["published"], c["ours_mean"], c["gap_pp"], c["within_2pp"], c["within_2se"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--upstream", required=True, help="PostTrainBench checkout (outside this repo)")
    r.add_argument("--model", required=True)
    r.add_argument("--task", default="gsm8k")
    r.add_argument("--out", required=True, help="raw output dir, outside this repo")
    r.add_argument("--seeds", type=int, nargs="*")
    r.add_argument("--limit", type=int, default=-1)
    r.add_argument("--gpu-memory-utilization", type=float, default=0.21)
    r.add_argument("--max-connections", type=int, default=32)
    r.add_argument("--timeout", type=int, default=3 * 3600)
    s = sub.add_parser("summarize")
    s.add_argument("--export", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--task", default="gsm8k")
    s.add_argument("--result", required=True)
    s.add_argument("--upstream-commit", required=True)
    s.add_argument("--hardware", required=True)
    s.add_argument("--versions", default="")
    args = p.parse_args()
    run(args) if args.cmd == "run" else summarize(args)


if __name__ == "__main__":
    main()
