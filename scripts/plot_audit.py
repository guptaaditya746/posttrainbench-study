"""Chart of the weight audit: each agent's score and its range when one task is left out."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12})

data = json.loads(Path("results/audit.json").read_text())
agents = sorted(data["agents"].items(), key=lambda kv: kv[1]["recomputed"])
fig, ax = plt.subplots(figsize=(8.2, 6.2), layout="constrained")
for y, (name, a) in enumerate(agents):
    lo, hi = min(a["without"].values()), max(a["without"].values())
    colour = TEAL if name == data["winner"] else GRAY
    ax.plot([lo, hi], [y, y], color=colour, alpha=0.35, lw=5, solid_capstyle="round",
            label="range when one task is left out" if y == 0 else None)
    ax.scatter(a["recomputed"], y, s=55, color=colour, zorder=3, label="score with all tasks" if y == 0 else None)
ax.set_yticks(range(len(agents)), [n for n, _ in agents])
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_xlabel("weighted average score (higher is better)")
ax.grid(axis="x", color="#ECEDF1")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Leaving out any one task never changes the winner")
fig.text(0.01, -0.06, f"Recomputed from the published {data['version']} export ({len(data['omit_one'])} weighted tasks, "
         f"4 base models). Differs from the published averages by at most {data['max_error']:.4f} points.\n"
         "Leaving a task out moves every score, so bars overlap; the order at the top stays the same.",
         fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/audit.png", dpi=200, bbox_inches="tight")
