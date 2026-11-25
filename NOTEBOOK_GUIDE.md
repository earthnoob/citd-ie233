# IE233 - Notebook workflow

## Integration with the existing Git repository

Extract this archive into the repository root (`citd-ie233`). It includes the new notebook and compatible copies of the prior data/graph modules and tests. Use `unzip -n` to keep files you have already edited. The bundled source recovery helper is reconstructed from the M0 PoC; keep your original implementation if it already works.

```bash
cd ~/Repositories/citd-ie233
# Change the archive path if it was saved elsewhere.
unzip -n ~/Downloads/IE233_Data_ProgramGraph_Notebook.zip
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
python -m jupyter notebook notebooks/01_data_and_program_graph.ipynb
```

Choose the Python kernel from the project `.venv`. If Jupyter does not list it:

```bash
python -m ipykernel install --user --name citd-ie233 --display-name 'Python (citd-ie233)'
```

In Jupyter, choose **Kernel > Restart Kernel and Run All Cells** (the label may vary by Jupyter version). This is the main execution path. No separate CLI scripts need to be run.

## Modes

- `DATA_MODE = "auto"` (default): if both existing masking manifests are present, reuse the 20-sample pilot. Otherwise rebuild from the downloaded archive.
- `DATA_MODE = "reuse"`: insist on using existing masked sources and manifests. No source download.
- `DATA_MODE = "rebuild"`: start after the archive is downloaded, selectively read metadata, recover source at the pinned commits (using the local source cache where available), validate labels, and mask annotations. Internet is needed for missing source files. This regenerates the audit and masking manifests, so back them up before rebuilding if you need to retain an earlier run.

Archive path: `data/raw/ManyTypes4PyDataset-v0.7.tar.gz`. The notebook does not download this archive. Keep generated files and data outside Git tracking as in the previous `.gitignore`.

`RUN_TESTS = True` runs existing unit tests. `FULL_DATASET_EDA = True` scans the full clean JSON archive to obtain a broader distribution of parameter labels (not all variable/return/class targets). Default False for a quick demo. Graphviz `dot` is optional; without it the notebook uses NetworkX/Matplotlib for graph figures. The default pilot limit is 20, not a training dataset.

## Outputs

- `data/interim/masking/` (reused or regenerated)
- `data/interim/program_graphs/`: JSON graphs, graph manifest, failures, summary
- `data/interim/notebook_logs/`: detailed per-stage logs
- `outputs/figures/notebook_data_graph/`: PNG/SVG charts and up to 3 graph illustrations
- `outputs/metrics/notebook_data_graph/`: CSV tables and notebook_summary.json

Inspect `graph_gate_passed` before reporting the results. If it is false, plots cover only successful graphs; inspect failures and correct the problem before marking the milestone complete. The optional full scan and quick pilot have different denominators and must not be conflated.

## Scope and verification

The notebook is a presentation and orchestration layer, not a new model. It uses the existing conservative basic-type, module-level parameter alignment and LibCST graph projection. It does not train a GGNN, embed sanitized docstrings, or measure Top-1/Top-5. Do not claim complete data flow analysis. Review source licenses before distributing notebook outputs that include code excerpts. The notebook is supplied without precomputed cell outputs; save it locally after executing real data for presentation.
