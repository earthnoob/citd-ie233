# Notebook 02 - Model training

Extract into the existing repository root, without replacing Notebook 01 or data:

```bash
unzip -n ~/Downloads/IE233_Notebook02_Model_Training.zip
source .venv/bin/activate
# Choose the appropriate wheel from https://pytorch.org/get-started/locally/.
# CPU-only Linux example:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-model.txt
python -m jupyter notebook notebooks/02_model_training.ipynb
```

For CUDA, install torch from the official selector instead of the CPU command. The notebook uses CUDA if `torch.cuda.is_available()`, otherwise CPU. Do not install an unnecessary CUDA toolkit or extra PyG extensions for this model. If the existing Python version has no compatible wheel, create a separate Python 3.12/3.13 venv and install both notebook and model requirements; point Jupyter to that kernel.

Run all cells in order. Notebook 02 requires the 500-sample data/interim/masking and data/interim/program_graphs artifacts on your own machine; outputs.zip alone is insufficient. It does not download data, rebuild graphs or execute recovered Python source.

Default class policy: retain labels with >=10 samples (expected six, 496 samples from the supplied summary), use group-disjoint ~70/15/15 splitting; merge repos sharing an exact original-file SHA-256. Require every class in all splits. If a class has <3 independent groups or the split fails, stop and collect more data rather than allow leakage. Exact file hashes do not detect near duplicates or copied functions in different files. Class threshold is chosen from the observed pilot distribution; later freeze the policy before a larger final experiment.

Models: B0_name, B0_doc, B1_syntax, B2_semantic. Majority baseline from training labels. B1/B2 use the same features and hyperparameters; only edge subset changes. Both add reverse edges and collapse multiple relation labels for each directed pair because ordinary GatedGraphConv is homogeneous. B1 keeps SYNTAX_CHILD and DECLARES; B2 includes all six relations. Docstrings: use only conservative first paragraph from masked source, drop summaries containing target name or common type words; no raw annotation, file path, label or hash is used as a feature. This is a heuristic and not a proof against all leakage. Review examples and report retained-doc coverage. B0_doc is a stronger textual baseline, but B1/B2 additionally receive program-wide names and syntax kinds, so comparison does not isolate edges alone; B1/B2 isolate the edge-set change.

Outputs: outputs/metrics/notebook_model_training/{class_policy.csv,split_manifest.csv,split_distribution.csv,training_history.csv,validation_metrics.csv,training_summary.json}; outputs/checkpoints/notebook_model_training/{vocab.json,run_config.json,*.pt}; figures in outputs/figures/notebook_model_training. The test partition is held out, no test metrics during training. Checkpoints saved as state_dict, not executable pickled model classes. Notebook 03 will load these to compute held-out results. A 6-class Top-5 score is weakly discriminative; include Top-1, Top-3 and Macro-F1.

Tests: python -m unittest discover -s tests -p test_model_pipeline.py -v . The supplied notebook has no fabricated outputs. Container verification covers syntax, data prep and textual forward/backward with synthetic data; PyG and actual training require your local environment.
