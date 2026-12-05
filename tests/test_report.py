import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pandas as pd

from src.scale.report import archived_split, historical_files, official_data


class ReportDataTests(unittest.TestCase):
    def test_restore_exact_split_from_archives_and_reject_changed_membership(self):
        exp = "v1/experiments/full_seed42/"
        rows = pd.DataFrame({"sample_id": ["a", "b", "c"], "repo_id": ["r1", "r2", "r3"]})
        expected = rows.assign(split=["train", "val", "test"]).sort_values(["split", "sample_id"])
        checksum = hashlib.sha256(expected.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        with TemporaryDirectory() as folder:
            with ZipFile(Path(folder) / "v1.zip", "w") as z:
                z.writestr("v1/data_graph/graph_metrics.csv", rows.to_csv(index=False))
                z.writestr(exp + "train_manifest.csv", expected.iloc[:0].to_csv(index=False))
                for key, sid in [("train", "a"), ("val", "b")]:
                    z.writestr(exp + f"packed_{key}/ids.json", json.dumps([sid]))
                z.writestr("v1/evaluation/full_seed42/test_predictions.csv", "model,sample_id\nB2_semantic,c\n")
            with historical_files(folder) as locate:
                got = archived_split(locate, {"split_sha256": checksum})
                pd.testing.assert_frame_equal(expected, got)
                with self.assertRaises(ValueError):
                    archived_split(locate, {"split_sha256": "wrong"})

    def test_explicit_missing_corpus_does_not_use_demo(self):
        with TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                official_data(Path(empty))
