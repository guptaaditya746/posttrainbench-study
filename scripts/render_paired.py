"""Build the decision table and interval plot from the study aggregates."""
from collections import Counter
import json
from pathlib import Path
import statistics


def figures(arms):
    def x(v):
        return 371+144*v
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="340" viewBox="0 0 930 340">',
           '<title>Observed lead and two ways to resample repeated runs</title>',
           '<rect width="930" height="340" fill="#ffffff"/>',
           '<g fill="#183748" font-family="sans-serif" font-size="16">',
           '<text x="24" y="34" font-weight="bold" font-size="23">The same lead looks less certain when runs stay together</text>',
           '<text x="24" y="62">Leader minus runner-up, weighted points. The vertical line marks a tie.</text>']
    for tick in (-1,0,1,2,3):
        color="#344754" if tick==0 else "#d2dbe0"
        parts.append(f'<path d="M{x(tick)} 83 V247" stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<text x="{x(tick)}" y="269" text-anchor="middle">{tick:+d}</text>')
    for i,(name,key) in enumerate([("Individual cells","cell"),("Whole experiments","grouped")]):
        y=128+i*84
        a,b = arms[key]["interval"]
        color=("#01665e","#883c16")[i]
        parts.append(f'<text x="24" y="{y+6}" font-weight="bold">{name}</text>')
        parts.append(f'<path d="M{x(a)} {y} H{x(b)}" stroke="{color}" stroke-width="5"/>')
        parts.append(f'<circle cx="{x(arms["raw_gap"])}" cy="{y}" r="8" fill="{color}" stroke="white" stroke-width="2"/>')
        for v in (a,b):
            parts.append(f'<text x="{x(v)}" y="{y-15}" text-anchor="middle" fill="{color}">{v:+.3f}</text>')
    parts.append('<text x="24" y="312">Dots show the observed lead. Lines span the central 95% of the resampled gaps on the same 24 cells.</text>')
    return "\n".join(parts+["</g>","</svg>",""])


def report(d,checks,extra):
    p=d["paired"]
    top,second=p["contrast"]
    totals = Counter()
    for arm in d["agents"].values():
        totals.update(arm["counts"])
    nearest=d["closest"]
    report = f"""# Does the leaderboard winner transfer?

In four leave-one-base-out comparisons the same leader emerged from each three-model panel and ranked first on {checks['base_wins']} of the four held-out models. The reconstructed lead over the runner-up was {p['raw_gap']:.4f} points. Treating whole experiment groups as the sampling unit produces a range that includes a reversal.

![Observed lead under two resampling schemes](../docs/figures/paired.svg)

## Run matching

The public viewer and score export agree on {totals['matched']} of {sum(totals.values())} cells across {len(d['agents'])} agents. We excluded {totals['different']} cells for different scores, {totals['missing']} with missing accuracy and {totals['count']} with the wrong run count. The only agents matching all 24 means and complete rounds were **{top}** and **{second}**. Their observed trial counts were {len(p['rounds'][0])} and {len(p['rounds'][1])} per cell. All retained rows carry the same judge version as the score export. Cell mismatches can reflect a scoring revision or the inclusion rules. Each rejected cell is listed in [the audit](paired.json).

The weighted gap reconstructed from rounded cells is {p['published_gap']:.6f}. The independently reconstructed gap is {p['raw_gap']:.6f}. The leader beats the runner-up in {checks['paired_wins']} of 24 cells. Experiment identifiers differ across the two agents, so the comparisons share tasks and base models, with independently drawn trials for each agent.

## Dependence matters

| Resampling unit | Central 95% range, points | Fraction at or below zero |
|---|---:|---:|"""
    for label,key in [("Within each matched cell","cell"),("Complete experiment groups","grouped")]:
        u=p[key]
        a,b=u["interval"]
        report+=f"\n| {label} | [{a:+.4f}, {b:+.4f}] | {100*u['nonpositive']:.3f}% |"
    report+=f"""

Of the {checks['total']} equally likely ordered bootstrap draws at group level, {checks['nonpositive']} gave a nonpositive aggregate difference. In the six individual cross-round comparisons, the observed margin ranged from {min(p['cross_gaps']):+.3f} to {max(p['cross_gaps']):+.3f}. Those contrasts reuse rounds. Resampling frequencies describe the observed data conditional on a chosen pair and fixed tasks. Selection from the same leaderboard and the small number of rounds preclude a population-level claim.

## Selecting an agent on three base models

| Held-out base | Selected | Winner on held-out base | Rank | Cost of selection (points) |
|---|---|---|---:|---:|"""
    for model,r in d["base_holdout"].items():
        report+=f'\n| {model} | {r["selected"]} | {r["best"]} | {r["test_rank"]} | {r["regret"]:.4f} |'
    report+=f"""

Mean regret was {checks["mean_regret"]:.4f} points. Regret compares the selected agent with the best of all 18 on the held-out base. The runner-up on the full board can differ from the agent that wins a particular holdout.

## Which changes matter?

The leader finished first on {checks["task_wins"]} of 63 nonempty task subsets with the original relative weights retained. At five tasks it won every panel. The closest rival under weight transfers was {nearest}. Moving {100*d["rivals"][nearest]["tie"]["mass"]:.3f} percentage points of total task weight could bring that rival level. The greedy calculation moves each unit from the largest remaining advantage to the smallest, which removes the most lead per unit. The [full allocation](paired.json) includes a feasible tie for every reachable competitor.

| Tasks retained | Panels | Leader wins | Lowest margin against runner-up |
|---:|---:|---:|---:|"""
    for n,r in checks["by_size"].items():
        report+=f'\n| {n} | {r["count"]} | {r["winners"].get(top,0)} | {r["min_gap"]:+.3f} |'
    report+="""

## Exploratory selection with smaller panels

Inside each outer split, choose the task subset minimizing average regret on three inner holdouts. For each inner fold, select on two bases and evaluate on the third using all tasks. Break equal panel losses by lexicographic task order. Then select on the three outer training bases using the chosen subset and measure full-task regret on the last base. The fixed-panel column averages regret across all same-size subsets. The four outer folds share data and the task costs vary.

| Tasks available | Mean nested regret | Mean fixed-panel regret | Worst nested regret | Held-out wins / 4 |
|---:|---:|---:|---:|---:|"""
    for n in range(1,7):
        group = [r for r in extra if r["budget"]==n]
        losses=[r["outer_regret"] for r in group]
        report+=f'\n| {n} | {statistics.mean(losses):.4f} | {statistics.mean(r["fixed_panel_mean"] for r in group):.4f} | {max(losses):.4f} | {losses.count(0)}/4 |'
    one = [r for r in extra if r["budget"] == 1]
    report += "\n\n### Which single task did the inner folds select?\n\n| Held-out base | Selected task | Selected agent | Regret |\n|---|---|---|---:|"
    for r in one:
        report += f'\n| {r["model"]} | {r["panel"][0]} | {r["chosen"]} | {r["outer_regret"]:.4f} |'
    report += "\n\nThe inner folds selected different single tasks, but each chose the same agent as the full panel in the corresponding outer fold. This is a retrospective stability check. Evaluating fewer tasks has different costs across benchmarks, and the same base family or dataset may appear in several folds."
    return report+"\n\n[Individual nested decisions](selection.json) · [Enumeration](panel.json) · [Run audit](paired.json) · [Methods](../docs/paired.md)\n"


if __name__=="__main__":
    d,checks,extra = [json.loads(Path(f"results/{key}.json").read_text()) for key in ("paired","panel","selection")]
    Path("docs/figures/paired.svg").write_text(figures(d["paired"]))
    Path("results/paired.md").write_text(report(d,checks,extra))
