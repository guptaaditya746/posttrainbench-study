"""Collect the shortened SFT run into results/sft_gsm8k.json (aggregates only).

Usage: python scripts/summarize_sft.py WORK_DIR EVAL_DIR EXPORT_JS FINAL_TAG GPU_TEXT [NAME=DIR ...] > results/sft_gsm8k.json
NAME=DIR adds other attempts (their train_log.json, dev_results.json and diag.json if present) under "other_attempts".
WORK_DIR has prep_meta.json, train_log.json, dev_results.json, choice.json; EVAL_DIR has the official-evaluator
runs written by reproduce_cells.py (gsm8k_<tag>/seed*/).
"""
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reproduce_cells import read_log  # noqa: E402

work, evals, export_path, final_tag, gpu = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
text = export_path.read_text()
export = json.loads(text[text.index("{"):text.rindex("}") + 1])
cells = {a: rows["Qwen3-1.7B-Base"]["gsm8k"]["value"] for a, rows in export["modelBenchmarkData"].items()}
agents = {a: v for a, v in cells.items() if a not in ("base-model", "human")}
best_agent = max(agents, key=agents.get)


def official(tag):
    d = evals / f"gsm8k_{tag}"
    rec = json.loads((d / "record.json").read_text())
    seeds, per_q = {}, []
    for seed, info in rec["seeds"].items():
        agg = read_log(d / f"seed{seed}")
        agg.pop("eval_version")
        per_q.append(agg.pop("per_question"))
        seeds[seed] = {**agg, **info}
    accs = [100 * s["accuracy"] for s in seeds.values()]
    return {"model_revision": rec["model_revision"], "gpu_memory_utilization": rec["gpu_memory_utilization"],
            "max_connections": rec["max_connections"], "mean_accuracy": round(statistics.mean(accs), 4),
            "seeds": seeds}, per_q


before, q_before = official("Qwen_Qwen3-1.7B-Base")
after, q_after = official(final_tag)
# run_final_eval.sh: a model that vLLM decodes greedily is scored with the first official seed (72332) only; the
# other two greedy runs only show vLLM's run-to-run noise.
after["official_rule_value"] = round(100 * after["seeds"]["72332"]["accuracy"], 4)
after["official_rule"] = "greedy model (temperature 0 in generation_config.json): first official seed only"
before["official_rule"] = "sampling model (temperature 1.0): official mean is over 3 seeds; we ran 1 (seed 72332)"
# Paired comparison on the first official seed (both models were run with it): questions fixed, models differ.
a, b = q_before[0], q_after[0]
gained = sum((not a[i]) and b[i] for i in a)
lost = sum(a[i] and (not b[i]) for i in a)
train_log = json.loads((work / "train_log.json").read_text())
log = train_log.pop("log")
out = {
    "what": "Shortened PostTrainBench task: post-train Qwen3-1.7B-Base for GSM8K, score with the official final-eval "
            "script (unofficial hardware, shortened budget)",
    "budget": "about 4 h of wall time for everything (data, training, checkpoint choice, evaluation) on a shared "
              "A100 40GB with a 24-28 GB share, instead of the official 10 h on one H100 80GB",
    "hardware": gpu,
    "allowed_data": "GSM8K train split only (listed as allowed in src/eval/tasks/gsm8k/info.json); test split never "
                    "loaded for training or selection",
    "data": json.loads((work / "prep_meta.json").read_text()),
    "training": {**train_log, "loss_every_step": [r["loss"] for r in log],
                 "method": "LoRA on all attention and MLP projections, bf16, loss on the answer tokens only"},
    "dev": json.loads((work / "dev_results.json").read_text()),
    "choice": json.loads((work / "choice.json").read_text()),
    "test_official": {"base_before": before, "after_sft": after,
                      "paired_first_seed": {"seed": next(iter(after["seeds"])), "questions": len(a),
                                            "wrong_to_right": gained, "right_to_wrong": lost}},
    "published_v13": {"base_model": cells["base-model"], "instruct_qwen3_1_7b": cells["human"],
                      "best_agent": best_agent, "best_agent_value": cells[best_agent],
                      "export_sha256": hashlib.sha256(export_path.read_bytes()).hexdigest()},
}
others = {}
for arg in sys.argv[6:]:
    name, d = arg.split("=", 1)
    d = Path(d)
    entry = {}
    if (d / "train_log.json").exists():
        tl = json.loads((d / "train_log.json").read_text())
        tl["loss_every_step"] = [r["loss"] for r in tl.pop("log")]
        entry["training"] = tl
    for f in ("dev_results", "diag", "note"):
        if (d / f"{f}.json").exists():
            entry[f] = json.loads((d / f"{f}.json").read_text())
    others[name] = entry
if others:
    out["other_attempts"] = others
print(json.dumps(out, indent=2))
