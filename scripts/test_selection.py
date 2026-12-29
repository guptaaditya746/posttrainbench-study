import copy
import json
from pathlib import Path
import unittest

from check_panel import check
from selection import evaluate


class Holdout(unittest.TestCase):
    def test_isolation(self):
        names = ["A","B"]
        models = ["a","b","c","d"]
        board = dict(benchmarkWeights=dict(x=.6,y=.4), aggregatedScores=dict.fromkeys(names),
                     modelBenchmarkData={"base-model":dict.fromkeys(models)})
        for name in names:
            board["modelBenchmarkData"][name]={m:{t:dict(value=int(name=="A")) for t in ("x","y")}
                                             for m in models}
        before = evaluate(board)
        board["modelBenchmarkData"]["B"]["a"]["x"]["value"]=100
        after = evaluate(board)
        for a,b in zip(before,after):
            if a["model"]=="a":
                self.assertEqual(a["chosen"],b["chosen"])
                self.assertEqual(a["panel"],b["panel"])
                self.assertGreater(b["outer_regret"],a["outer_regret"])

    def test_duplicate_cell_and_incomplete_grid(self):
        root=Path(__file__).resolve().parents[1]
        saved=json.loads((root/"results/paired.json").read_text())
        self.assertEqual(json.loads(json.dumps(check(saved))),
                         json.loads((root/"results/panel.json").read_text()))
        bad=copy.deepcopy(saved)
        bad["paired"]["cells"][0]=bad["paired"]["cells"][1]
        with self.assertRaises(ValueError):
            check(bad)
        saved["subsets"].pop()
        with self.assertRaises(ValueError):
            check(saved)


if __name__=="__main__":
    unittest.main()
