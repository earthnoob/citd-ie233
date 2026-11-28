
# IE233 - Python Type Prediction with GNN

## Course

IE233 - Social Network Analysis and Modeling

## Project Topic

Graph Neural Networks in Program Analysis:
Predicting Types in Dynamically Typed Languages

## Objective

Build a Graph Neural Network that predicts Python
variable and function parameter types using textual
features and program graph relationships.

## Proposed Architecture

- Dataset: ManyTypes4Py
- Program analysis: LibCST and Python AST
- Node features: Variable names and docstrings
- Graph relationships:
  - Variable-Usage
  - Function-Parameter
  - Assignment
- GNN: Gated Graph Neural Network (GGNN)
- Framework: PyTorch Geometric

## Evaluation

- Textual vs. Structural comparison
- Top-1 Accuracy
- Top-5 Accuracy
- Macro-F1
- Confusion Matrix
- Function parameter prediction analysis

## Project Status

- [ ] M0 - Dataset validation
- [ ] M1 - Program graph construction
- [ ] M2 - Baseline and GGNN implementation
- [ ] M3 - Optimization and evaluation
- [ ] M4 - Demo and documentation

## Dataset

ManyTypes4Py v0.7:
https://zenodo.org/records/5244636

## Current Stage

Project initialization.

Dataset suitability and source-label alignment
have not yet been validated.

## How to run

- Install Pytorch for CUDA:
  
`python -m pip install torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu128`

- Then install the rest of the packages:
`python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
python -m pip install -r requirements-model.txt`

- Finally, start the notbook environment:

`python -m ipykernel install --user \
    --name citd-ie233 \
    --display-name "Python (citd-ie233)"`

