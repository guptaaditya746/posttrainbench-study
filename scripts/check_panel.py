"""Use the stored aggregate results to verify exact grouped uncertainty and subset coverage."""
import json
import math
from pathlib import Path
import statistics
from itertools import product
from collections import Counter


def check(report):
    rows = report["paired"]
    a,b = rows["rounds"]
    if len(a)!=2 or len(b)!=3:
        raise ValueError("incomplete round groups")
    full = sorted(sum(x)/len(x)-sum(y)/len(y)
                  for x in product(a,repeat=len(a)) for y in product(b,repeat=len(b)))
    if not math.isclose(statistics.mean(full),rows["raw_gap"],abs_tol=1e-10):
        raise ValueError("group gap changed")
    n = len(full)
    losses = sum(x<=0 for x in full)
    if n!=rows["group_support"] or losses/n!=rows["exact_group_nonpositive"]:
        raise ValueError("inconsistent support")
    if len({(v['task'],v['model']) for v in rows["cells"]})!=24:
        raise ValueError("repeated cell")
    if not math.isclose(sum(v["weight"]*v["gap"]/4 for v in rows["cells"]),rows["raw_gap"]):
        raise ValueError("incorrect weighting")
    panels=report["subsets"]
    if len({tuple(sorted(x["tasks"])) for x in panels})!=63:
        raise ValueError("missing task panels")
    leader = rows["contrast"][0]
    by_size = {}
    for k in range(1,7):
        group = [p for p in panels if len(p["tasks"])==k]
        if len(group)!=math.comb(6,k):
            raise ValueError("wrong subset count")
        by_size[k]=dict(winners=Counter(p["winner"] for p in group),count=len(group),
                        min_gap=min(p["top_margin"] for p in group))
    for rival,info in report["rivals"].items():
        tie = info["tie"]
        if tie:
            dist = tie["distribution"]
            if min(dist.values())<0 or abs(sum(dist.values())-1)>1e-8:
                raise ValueError("infeasible transfer")
            if abs(sum(v*info["task_gaps"][k] for k,v in dist.items()))>1e-8:
                raise ValueError("incorrect transfer")
    return dict(nonpositive=losses,total=n,exact=[full[n//40],full[-1-n//40]],
                by_size=by_size,base_wins=sum(m["test_rank"]==1 for m in report["base_holdout"].values()),
                mean_regret=statistics.mean(m["regret"] for m in report["base_holdout"].values()),
                task_wins=sum(p["winner"]==leader for p in panels),
                paired_wins=sum(c["gap"]>0 for c in rows["cells"]),
                included=[name for name,x in report["agents"].items() if x["counts"].get("matched")==24])


if __name__=="__main__":
    profile = check(json.loads(Path("results/paired.json").read_text()))
    print(profile)
    Path("results/panel.json").write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")
