import csv
import json
import unittest
from unittest.mock import patch

from src.graph.build_program_graph import build_program_graph
from src.scale.demo import EXAMPLE, SAMPLE, predict_source, verify_sample


class OfflineSampleTests(unittest.TestCase):
    def test_training_examples_rebuild_exactly(self):
        rows = verify_sample()
        self.assertEqual(len(rows), 3)
        for row in rows:
            with self.subTest(sample=row["sample_id"]):
                self.assertEqual(row["split"], "train")
                snippet = (SAMPLE / row["source"]).read_text(encoding="utf-8")
                function = row["function"].rsplit(".", 1)[-1]
                graph = build_program_graph(snippet, function, row["target"])
                saved = json.loads((SAMPLE / row["graph"]).read_text(encoding="utf-8"))
                self.assertEqual(graph, saved)

    def test_cpu_demo_reproduces_archived_probabilities_offline(self):
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network call")):
            _, scores = predict_source(EXAMPLE, "normalize_text", "value")
        with (SAMPLE / "results/demo_prediction.csv").open(encoding="utf-8", newline="") as stream:
            expected = {r["label"]: float(r["softmax_score"]) for r in csv.DictReader(stream)}
        self.assertEqual(set(scores.label), set(expected))
        for row in scores.itertuples():
            self.assertAlmostEqual(row.softmax_score, expected[row.label], delta=1e-5)
