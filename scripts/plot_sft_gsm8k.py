"""Chart of the shortened SFT run: training loss, and official GSM8K test accuracy before/after against published cells."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 11})

d = json.loads(Path("results/sft_gsm8k.json").read_text())
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.3]})

loss = d["training"]["loss_every_step"]
ax.plot(range(1, len(loss) + 1), loss, color=GRAY, lw=1, alpha=0.6, label="each step")
k = 10
smooth = [sum(loss[max(0, i - k + 1):i + 1]) / len(loss[max(0, i - k + 1):i + 1]) for i in range(len(loss))]
ax.plot(range(1, len(loss) + 1), smooth, color=TEAL, lw=2, label=f"mean of last {k} steps")
for name in d["dev"]:
    if name.startswith("step"):
        ax.axvline(int(name[4:]), color="#DADCE3", lw=1, zorder=0)
        ax.text(int(name[4:]), max(loss), f" checkpoint\n {name}", fontsize=8, color=MUTED, va="top")
ax.set_xlabel("training step (32 examples each)")
ax.set_ylabel("loss on answer tokens")
ax.set_title("LoRA training on GSM8K train")
ax.legend(frameon=False, fontsize=8, loc="center right")
ax.grid(axis="y", color="#ECEDF1")

t = d["test_official"]
p = d["published_v13"]
rows = [
    ("base, published", p["base_model"], None, GRAY),
    ("base, ours (before)", t["base_before"]["mean_accuracy"], t["base_before"], TEAL),
    ("after our SFT\n(greedy, official seed)", t["after_sft"]["official_rule_value"], None, ORANGE),
    (f"best agent, published\n({p['best_agent']}, 10 h H100)", p["best_agent_value"], None, GRAY),
    ("official instruct model,\npublished", p["instruct_qwen3_1_7b"], None, GRAY),
]
for y, (label, value, run, colour) in enumerate(rows):
    bx.barh(y, value, color=colour, height=0.55, alpha=0.45 if colour == GRAY else 0.9)
    seeds = "" if run is None else f"  ({len(run['seeds'])} seed{'s' if len(run['seeds']) > 1 else ''})"
    bx.text(value + 1, y, f"{value:.2f}%{seeds}", va="center", fontsize=9, color=INK)
bx.set_yticks(range(len(rows)), [r[0] for r in rows])
bx.invert_yaxis()
bx.set_xlim(0, 105)
bx.set_xlabel(f"GSM8K test accuracy, % (official final-eval script, "
              f"{next(iter(t['after_sft']['seeds'].values()))['n']:,} questions)")
bx.set_title("Official evaluator: before and after")
bx.grid(axis="x", color="#ECEDF1")
fig.suptitle(f"Shortened PostTrainBench cell, Qwen3-1.7B-Base on GSM8K: unofficial hardware ({d['hardware']}), "
             "about 4 h instead of 10 h", x=0.01, ha="left", fontsize=9, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/sft_gsm8k.png", dpi=200, bbox_inches="tight")
