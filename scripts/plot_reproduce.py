"""Chart of the reproduction: published v1.3 cell against our score with the official evaluator."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, GRAY, INK, MUTED = "#005E73", "#8A8FA3", "#1F2230", "#6B6F80"
SEQ = ["#E3EEF1", "#9CC3CE", "#4B8FA3", "#005E73"]  # one hue, light to dark: correct in 0..3 of 3 seeds
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 11})

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/reproduce_gsm8k.json")
data = json.loads(src.read_text())
cells = data["cells"]
label = {"base-model": "base", "human": "instruct"}
names = [f"{c['model'].split('/')[-1]}\n({label[c['export_row']]}, {c['task']}, {len(c['ours_per_seed'])} seed"
         f"{'s' if len(c['ours_per_seed']) > 1 else ''})" for c in cells]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 1.6 + 1.1 * len(cells)), layout="constrained",
                             gridspec_kw={"width_ratios": [1.5, 1]})
for y, c in enumerate(cells):
    se2 = 2 * c["se_of_gap_pp"]
    ax.errorbar(c["ours_mean"], y, xerr=se2, fmt="none", ecolor=TEAL, alpha=0.45, lw=5, capsize=0)
    ax.scatter(list(c["ours_per_seed"].values()), [y + 0.18] * len(c["ours_per_seed"]), s=14, color=TEAL,
               alpha=0.6, label="ours, each seed" if y == 0 else None)
    ax.scatter(c["ours_mean"], y, s=70, color=TEAL, zorder=3, label="ours, mean of seeds (bar = ±2 SE)" if y == 0 else None)
    ax.scatter(c["published"], y, s=80, marker="D", facecolor="white", edgecolor=INK, lw=1.5, zorder=4,
               label="published v1.3" if y == 0 else None)
    lo, hi = min(c["ours_mean"], c["published"]) - se2, max(c["ours_mean"], c["published"]) + se2
    right = hi < 70  # write the gap on whichever side has room
    ax.annotate(f"gap {c['gap_pp']:+.2f} pp", (hi + 2 if right else lo - 2, y), va="center",
                ha="left" if right else "right", fontsize=9, color=INK)
ax.set_yticks(range(len(cells)), names)
ax.set_ylim(-0.6, len(cells) - 0.3)
ax.set_xlim(0, 105)
ax.set_xlabel(f"accuracy, % ({cells[0]['questions']:,} questions per seed)")
ax.grid(axis="x", color="#ECEDF1")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32 if len(cells) <= 2 else -0.2), ncol=3, fontsize=8)
ax.set_title("Our score against the published cell")

labelled = set()
for y, c in enumerate(cells):
    hist = c["questions_correct_in_k_of_seeds"]  # each question: in how many of this model's seeds it was right
    left = 0
    for k in range(len(c["ours_per_seed"]) + 1):
        n = hist.get(str(k), 0)
        bx.barh(y, n, left=left, color=SEQ[k], edgecolor="white", lw=2, height=0.55,
                label=None if k in labelled else f"right in {k} seed{'s' if k != 1 else ''}")
        labelled.add(k)
        if n > 60:
            bx.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=8,
                    color="white" if k >= 2 else INK)
        left += n
bx.set_yticks(range(len(cells)), [""] * len(cells))
bx.set_ylim(-0.6, len(cells) - 0.3)
bx.set_xlabel("number of questions")
bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32 if len(cells) <= 2 else -0.2), ncol=2, fontsize=8)
bx.set_title("How stable is each answer across seeds?")
gpu = data["hardware"]
fig.suptitle(f"Official PostTrainBench final evaluator, re-run on unofficial hardware ({gpu})",
             x=0.01, ha="left", fontsize=9, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(f"docs/figures/{src.stem}.png", dpi=200, bbox_inches="tight")
