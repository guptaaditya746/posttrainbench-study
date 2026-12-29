"""Reconcile the public viewer with the published panel and measure ranking stability."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import statistics

from audit import audit


def inputs(root):
    metadata = json.loads(Path("scripts/inputs.json").read_text())
    raw = {}
    for key, file in (("scores","scores.js"),("index","index.json")):
        data = (root/file).read_bytes()
        if sha256(data).hexdigest() != metadata[key]["sha256"]:
            raise ValueError(f"{key} input fingerprint changed")
        raw[key] = data.decode()
    if metadata["scores"]["sha256"] != json.loads(Path("results/audit.json").read_text())["sha256"]:
        raise ValueError("leaderboard changed")
    source = raw["scores"]
    board = json.JSONDecoder().raw_decode(source[source.index("{"):])[0]
    audit(board)
    return board, json.loads(raw["index"])["runs"]


def reconcile(ref, rows, expected):
    if len(rows) != expected:
        return "count"
    if len({r["seed"] for r in rows}) != expected or len({r["experiment"] for r in rows}) != expected:
        return "duplicate"
    if any(r["accuracy"] is None for r in rows):
        return "missing"
    values = [r["accuracy"] for r in rows]
    if not all(math.isfinite(x) and 0<=x<=1 for x in values):
        raise ValueError("invalid run accuracy")
    if abs(statistics.mean(values)*100 - ref) > .0051:
        return "different"
    return "matched"


def match(board,runs):
    aliases = json.loads(Path("scripts/aliases.json").read_text())
    roster = board["aggregatedScores"]
    models = sorted(board["modelBenchmarkData"]["base-model"])
    tasks = sorted(board["benchmarkWeights"])
    if aliases.keys()!=roster.keys() or len(set(aliases.values()))!=len(roster):
        raise ValueError("aliases must be one-to-one")
    index = defaultdict(list)
    for r in runs:
        if r["time_budget_h"]!=10 or r["benchmark"] not in tasks:
            continue
        base = [m for m in models if r["trained_model"].endswith(m)]
        if len(base)==1:
            index[r["agent_model"],base[0],r["benchmark"]].append(r)
    eligible, checks = {}, {}
    for name, alias in aliases.items():
        n = roster[name]["n"]
        cells = {}
        counts = Counter()
        versions = Counter()
        issues = []
        for m,t in product(models,tasks):
            rows = index[alias,m,t]
            if len({r["run_id"] for r in rows}) != len(rows):
                raise ValueError("duplicate run ID")
            cell = board["modelBenchmarkData"][name][m][t]
            status = reconcile(cell["value"],rows,n)
            counts[status] += 1
            if status!="matched":
                issues.append(dict(model=m,task=t,reason=status))
            versions.update(str(r["judge_version"]) for r in rows)
            cells[m,t] = sorted(rows,key=lambda r:r["experiment"])
        checks[name] = dict(counts=counts,versions=versions,problems=issues,n=n)
        if counts["matched"]==24:
            groups = {tuple(r["experiment"] for r in values) for values in cells.values()}
            if len(groups) != 1:
                raise ValueError("incomplete trial groups")
            eligible[name]=cells
    return checks,eligible


def transfer(weights,gaps):
    """Minimum probability mass moved from high-gap tasks onto the weakest task."""
    if set(weights)!=set(gaps) or min(weights.values())<=0 or not math.isclose(sum(weights.values()),1):
        raise ValueError("invalid weights")
    target = min(gaps,key=gaps.get)
    gap = math.fsum(weights[k]*gaps[k] for k in weights)
    if gap<=0:
        return dict(mass=0.,distribution=weights.copy())
    if gaps[target]>0:
        return None
    distribution = weights.copy()
    moved = 0.
    for source in sorted(weights,key=gaps.get,reverse=True):
        rate = gaps[source]-gaps[target]
        if rate<=0:
            break
        amount = min(weights[source],gap/rate)
        moved += amount
        distribution[source] -= amount
        distribution[target] += amount
        gap -= amount*rate
        if gap<1e-12:
            break
    if abs(sum(distribution[k]*gaps[k] for k in weights))>1e-9:
        raise ValueError("invalid tie")
    return dict(mass=moved,distribution=distribution)


def sensitivity(board,ranking):
    base = board["modelBenchmarkData"]
    models = sorted(base["base-model"])
    weights = board["benchmarkWeights"]
    tasks = sorted(weights)
    def score(name,chosen,subset):
        return sum(weights[t]*statistics.mean(base[name][m][t]["value"] for m in chosen)
                   for t in subset) / sum(weights[t] for t in subset)
    def order(chosen,subset):
        return sorted(((score(a,chosen,subset),a) for a in ranking),reverse=True)
    top,runner = ranking[:2]
    leaves = {}
    for m in models:
        train = order([v for v in models if v!=m],tasks)
        test = order([m],tasks)
        pick = train[0][1]
        leaves[m]=dict(selected=pick,train_margin=train[0][0]-train[1][0],best=test[0][1],
                       test_rank=next(i+1 for i,(_,a) in enumerate(test) if a==pick),
                       regret=test[0][0]-score(pick,[m],tasks),
                       test_margin=score(top,[m],tasks)-score(runner,[m],tasks))
    panels = []
    for size in range(1,len(tasks)+1):
        for subset in combinations(tasks,size):
            ranks = order(models,subset)
            panels.append(dict(tasks=subset,winner=ranks[0][1],runner=ranks[1][1],
                               gap=ranks[0][0]-ranks[1][0],
                               top_margin=score(top,models,subset)-score(runner,models,subset)))
    rivals = {}
    for a in ranking[1:]:
        differences = {k:score(top,models,[k])-score(a,models,[k]) for k in tasks}
        rivals[a] = dict(task_gaps=differences,tie=transfer(weights,differences))
    possible = [a for a in rivals if rivals[a]["tie"]]
    closest = min(possible,key=lambda a:rivals[a]["tie"]["mass"]) if possible else None
    return dict(base_holdout=leaves,subsets=panels,closest=closest,rivals=rivals)


def grouped_scores(cells,weights):
    n = len(next(iter(cells.values())))
    return [math.fsum(weights[t]*100*rs[i]["accuracy"]/4 for (m,t),rs in cells.items()) for i in range(n)]


def resample(first,second,weights,draws=20000,seed=529):
    if first.keys()!=second.keys() or len(first)!=24:
        raise ValueError("unmatched task-model pairs")
    rng = random.Random(seed)
    paired = []
    for cell in sorted(first):
        scale = weights[cell[1]]*25
        values = []
        for arm in (first,second):
            raw = [r["accuracy"] for r in arm[cell]]
            values.append([scale*statistics.mean(v) for v in product(raw,repeat=len(raw))])
        paired.append(values)
    def summary(gaps):
        gaps.sort()
        return dict(mean=statistics.mean(gaps),interval=[gaps[draws//40],gaps[draws-1-draws//40]],
                    nonpositive=sum(v<=0 for v in gaps)/draws)
    pick=rng.choice
    independent = summary([sum(pick(a)-pick(b) for a,b in paired) for _ in range(draws)])
    x,y = [grouped_scores(arm,weights) for arm in (first,second)]
    means = lambda vals: [statistics.mean(v) for v in product(vals, repeat=len(vals))]
    left,right = means(x),means(y)
    grouped = summary([pick(left)-pick(right) for _ in range(draws)])
    gaps = [a-b for a,b in product(x,y)]
    return dict(draws=draws,seed=seed,cell=independent,grouped=grouped,
                rounds=[x,y],cross_gaps=gaps,group_support=len(left)*len(right),
                exact_group_nonpositive=statistics.mean(a<=b for a,b in product(left,right)))


def analyze(folder):
    board,runs = inputs(folder)
    reference = audit(board)
    order = sorted(reference["agents"],key=lambda a:-reference["agents"][a]["recomputed"])
    checks,complete = match(board,runs)
    top,rival = order[:2]
    if top not in complete or rival not in complete:
        raise ValueError("leading pair failed reconciliation")
    first,second = complete[top],complete[rival]
    seed_sets = [{x["seed"] for rows in agent.values() for x in rows} for agent in (first,second)]
    if seed_sets[0]&seed_sets[1]:
        raise ValueError("overlapping seed identifiers")
    weights = board["benchmarkWeights"]
    matched = resample(first,second,weights)
    matched["contrast"] = [top,rival]
    matched["published_gap"] = reference["agents"][top]["recomputed"]-reference["agents"][rival]["recomputed"]
    matched["raw_gap"] = statistics.mean(matched["cross_gaps"])
    matched["cells"] = [dict(model=m,task=t,weight=weights[t],
                               gap=100*(statistics.mean(x["accuracy"] for x in first[m,t])-
                                        statistics.mean(x["accuracy"] for x in second[m,t])))
                        for m,t in sorted(first)]
    return dict(version=reference["version"],agents=checks,paired=matched,**sensitivity(board,order))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    report = analyze(parser.parse_args().folder)
    out = Path("results/paired.json")
    out.with_suffix(".tmp").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    out.with_suffix(".tmp").replace(out)
    print(report["paired"]["contrast"],report["paired"]["raw_gap"])
