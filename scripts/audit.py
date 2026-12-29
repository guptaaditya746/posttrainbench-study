"""Recompute published means from the static v1.3 export. No script execution."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def audit(data):
    weights = data["benchmarkWeights"]
    methods = data["modelBenchmarkData"]
    models = sorted(methods["base-model"])
    if len(models)!=4 or len(weights)!=6 or min(weights.values())<=0 or not math.isclose(sum(weights.values()),1):
        raise ValueError("unexpected scoring version")
    out = {}
    for agent, published in data["aggregatedScores"].items():
        rows = methods[agent]
        if sorted(rows)!=models:
            raise ValueError("inconsistent model panels")
        cells = [rows[m][k] for m in models for k in weights]
        if not all(math.isfinite(c["value"]) for c in cells):
            raise ValueError("missing score")
        per_task = {k: statistics.mean(rows[m][k]["value"] for m in models) for k in weights}
        score = sum(per_task[k]*w for k,w in weights.items())
        missing = {k:(score-per_task[k]*w)/(1-w) for k,w in weights.items()}
        out[agent] = dict(recomputed=score, published=published["avg"], fallback=sum(bool(c.get("fallbackType")) for c in cells),
                          without=missing, error=abs(score-published["avg"]))
    if not out:
        raise ValueError("empty results")
    winner = max(out,key=lambda a:out[a]["recomputed"])
    winners = {k:max(out,key=lambda a:out[a]["without"][k]) for k in weights}
    return dict(version=data["resultsVersion"], winner=winner, omit_one=winners,
                max_error=max(v["error"] for v in out.values()), agents=out)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    path = parser.parse_args().export
    raw = path.read_text()
    report = audit(json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0])
    report["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    Path("results/audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(len(report["agents"]),report["max_error"], report["winner"],report["omit_one"])
