"""CPU checks for the small text helpers of scripts/sft_gsm8k.py (standard library only)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sft_gsm8k  # noqa: E402


class CleanReasoningTest(unittest.TestCase):
    def test_drops_calculator_annotations(self):
        self.assertEqual(sft_gsm8k.clean_reasoning("She has 2*3=<<2*3=6>>6 apples.\n"), "She has 2*3=6 apples.")

    def test_keeps_text_without_annotations(self):
        self.assertEqual(sft_gsm8k.clean_reasoning("  5 + 5 = 10  "), "5 + 5 = 10")


if __name__ == "__main__":
    unittest.main()
