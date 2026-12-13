"""Small regression tests without the task data or trained weights."""

import unittest
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import metrics


class MetricsTest(unittest.TestCase):
    def test_denominator_includes_missing_pool_and_targets_outside_pool(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            path.write_text("request_id,item_ids\n1_2,8 5\n2_3,\n", encoding="utf-8")
            np.savez(path.parent / "pool.npz", keys=[[1, 2]], ids=[[8, 5, 0]], n=[2])
            report = metrics(path, {"1_2": {5, 7}, "2_3": {9}})
            self.assertEqual(report["queries"], 2)
            self.assertEqual(report["recall100"], 0.25)
            self.assertAlmostEqual(report["ndcg10"], 0.5 / (1 + log2(3)))

    def test_recall_stops_at_100(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            path.write_text("request_id,item_ids\n1_2,101\n", encoding="utf-8")
            np.savez(path.parent / "pool.npz", keys=[[1, 2]], ids=[np.arange(1, 102)], n=[101])
            report = metrics(path, {"1_2": {101}})
            self.assertEqual(report["recall100"], 0.0)
            self.assertEqual(report["ndcg10"], 1.0)
