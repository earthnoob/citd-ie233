# Notebook 03 — Evaluation & Demo (IE233)

## Integration
Extract this archive at the root of the existing citd-ie233 repository.
It adds only:
- notebooks/03_model_evaluation.ipynb
- src/model/evaluate.py
- tests/test_model_evaluation.py
- NOTEBOOK03_GUIDE.md

Do NOT delete or overwrite Notebook 01/02 outputs. Keep data/interim/masking,
data/interim/program_graphs, and outputs/checkpoints/notebook_model_training.
Use the same .venv and Jupyter kernel as Notebook 02. No new dependencies.

```bash
python -m unittest discover -s tests -p 'test_model_evaluation.py' -v
python -m jupyter notebook notebooks/03_model_evaluation.ipynb
```

Restart kernel and run all cells. Notebook checks manifest hashes, saved split,
repo and original-file hash isolation, train vocabulary, and reproduction of
validation metrics before proceeding to test. It does not train or tune models.
If the reproduction assertion fails, investigate before proceeding; don't bypass it.

Results:
- outputs/metrics/notebook_evaluation/
  - evaluation_summary.json, test_metrics.csv, per_class_metrics.csv
  - test_predictions.csv, confusion_*.csv, int_float_confusion.csv
  - paired_outcomes.csv, context_subgroup_metrics.csv, qualitative_cases.csv
- outputs/figures/notebook_evaluation/
  - test_comparison.png, confusion_*.png, per_class_f1.png, demo_prediction.png

The demo only parses Python source. It never executes that source. Target must be
an unannotated module-level parameter. Softmax scores are not calibrated confidence.

Caveats: manifest hashes do not individually fingerprint every graph file;
near-duplicates across repos are not guaranteed absent. The evaluation is
exploratory on one fixed split, six classes and limited minority-class support.
Do not tune based on test results. B1 vs B2 compares connectivity changes, not
learned edge-specific weights. The majority ranking uses train class counts.

Verification in authoring environment: notebook schema and all code cells compiled;
four unit tests passed; both B0 checkpoints from the provided archive loaded strictly
and ran a synthetic CPU forward. No PyG/LibCST or actual masked sources/graphs
available here, so GGNN execution and held-out evaluation are not yet verified.
