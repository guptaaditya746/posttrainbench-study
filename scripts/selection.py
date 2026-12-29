"""Post-hoc sensitivity: choose a task panel without inspecting the held-out base."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics

from paired import inputs


def evaluate(board):
    weights = board["benchmarkWeights"]
    data = board["modelBenchmarkData"]
    agents = sorted(board["aggregatedScores"])
    tasks = sorted(weights)
    models = sorted(data["base-model"])
    full = {a:{m:sum(weights[t]*data[a][m][t]["value"] for t in tasks) for m in models} for a in agents}
    records = []
    for outer in models:
        train = [m for m in models if m!=outer]
        for k in range(1,len(tasks)+1):
            trials = []
            for group in combinations(tasks,k):
                scores = {(a,m):sum(weights[t]*data[a][m][t]["value"] for t in group)
                          for a in agents for m in train}
                def select(dev):
                    # Resolve score ties by canonical agent name.
                    return min(agents,key=lambda a:-sum(scores[a,m] for m in dev))
                losses = []
                for hidden in train:
                    pick = select([m for m in train if m!=hidden])
                    losses.append(max(full[a][hidden] for a in agents)-full[pick][hidden])
                trials.append((statistics.mean(losses),group,select(train)))
            # The outer model is excluded from all panel choices.
            best_dev,subset,winner = min(trials)
            oracle = max(full[a][outer] for a in agents)
            regret = [oracle-full[a][outer] for _,_,a in trials]
            records.append(dict(model=outer,budget=k,panel=subset,chosen=winner,
                                inner_regret=best_dev,outer_regret=oracle-full[winner][outer],
                                fixed_panel_mean=statistics.mean(regret),
                                fixed_panel_worst=max(regret),n=len(trials),
                                zero_regret=sum(x==0 for x in regret)))
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    board,_=inputs(p.parse_args().folder)
    Path("results/selection.json").write_text(json.dumps(evaluate(board),indent=2,allow_nan=False)+"\n")
