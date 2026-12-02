"""Run the published B2 checkpoint on an unannotated Python function."""
import argparse
import hashlib
import json
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[2] / "data/sample"
EXAMPLE = "def normalize_text(value):\n    return value.strip().lower()\n"


def verify_sample():
    """Verify the copy shipped in Git, including graphs, weights and saved scores."""
    checksums = json.loads((SAMPLE / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in checksums.items():
        if hashlib.sha256((SAMPLE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Sample checksum mismatch: {name}")
    return json.loads((SAMPLE / "samples.json").read_text(encoding="utf-8"))


def predict_source(source, function, target):
    from src.model.evaluate import demo_predict

    verify_sample()
    directory = SAMPLE / "model"
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    return demo_predict(source, function, target, vocab, config, directory, "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Python file containing the module-level function")
    parser.add_argument("--function", default="normalize_text")
    parser.add_argument("--target", default="value")
    args = parser.parse_args()
    source = EXAMPLE if args.source is None else args.source.read_bytes()
    _, probabilities = predict_source(source, args.function, args.target)
    print(probabilities.to_string(index=False))


if __name__ == "__main__":
    main()
