'''
The classic mode (no prompt_builder, or a classic one) must produce the same
queries and the same result columns as Evalia 0.5.1 (99aed0f).
Reference data and cases: tests/compat_cases.py.
'''

import json
import unittest

from .compat_cases import FIXTURE, query_cases, reading_cases, reading_output


class TestClassicCompat(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.reference = json.load(f)

    def test_queries_unchanged(self):
        cases = query_cases()
        self.assertEqual(len(cases), len(self.reference["queries"]))
        for name, evaluator in cases:
            with self.subTest(case=name):
                self.assertEqual(evaluator.build_gpt_queries(), self.reference["queries"][name])

    def test_reading_unchanged(self):
        cases = reading_cases()
        self.assertEqual(len(cases), len(self.reference["reading"]))
        for name, evaluator in cases:
            with self.subTest(case=name):
                self.assertEqual(reading_output(evaluator), self.reference["reading"][name])


if __name__ == "__main__":
    unittest.main()
