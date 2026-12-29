"""Print a deterministic synthetic example from a source checkout."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from posttrainbench_study.baseline import demo

if __name__ == "__main__":
    print(json.dumps({"synthetic": True, "metrics": demo()}, indent=2, allow_nan=False))
