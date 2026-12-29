import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from posttrainbench_study.baseline import select_checkpoint


class BaselineTests(unittest.TestCase):
    def test_known_result(self):
        self.assertAlmostEqual(select_checkpoint([(2, 0.5), (3, 0.9)], 2)["minutes"], 2)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            select_checkpoint([(5, 0.8)], 4)
