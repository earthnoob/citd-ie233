"""Create one annotation-masked source per verified parameter (M0 pilot).

The input manifest contains only source/target identity. The label manifest
is separate and must never be used to construct graph features.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import libcst as cst

from .audit_parameter_alignment import basic_type, function_arguments


class MaskingError(ValueError):
    """An ambiguous, stale or unsupported sample cannot be masked safely."""


def select_target(tree: ast.Module, function: str, symbol: str):
    """Select exactly one module-level function and its parameter."""
    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function
    ]
    if len(functions) != 1:
        raise MaskingError(f"Expected one module-level function: {function}")
    node = functions[0]
    args = [arg for arg in function_arguments(node) if arg.arg == symbol]
    if len(args) != 1:
        raise MaskingError(f"Expected one parameter: {function}::{symbol}")
    return node, args[0]


def parse_source(source: bytes) -> ast.Module:
    # Parse type comments as well, so legacy PEP 484 hints cannot silently
    # remain as an alternate annotation on the target.
    return ast.parse(source, type_comments=True)


def ast_shape(tree: ast.Module) -> str:
    # Line shifts after removing multiline annotations are legitimate.
    # TypeIgnore.lineno is an AST field rather than a location attribute.
    for ignore in tree.type_ignores:
        ignore.lineno = 0
    return ast.dump(tree, include_attributes=False)


def mask_parameter(source: bytes, function: str, symbol: str) -> bytes:
    """Remove the selected annotation only; do not take a label argument.

    A CST edit retains comments, formatting, and original encoding. An
    independent AST comparison checks that the only syntactic change is
    removal of the selected annotation. Docstrings/comments are retained
    for inspection, NOT certified as safe text features by this function.
    """
    before = parse_source(source)
    node, target = select_target(before, function, symbol)
    if target.annotation is None:
        raise MaskingError("Target annotation is missing")
    if node.type_comment is not None or target.type_comment is not None:
        raise MaskingError("Legacy function/parameter type comment unsupported")

    module = cst.parse_module(source)
    candidates = [
        (index, item) for index, item in enumerate(module.body)
        if isinstance(item, cst.FunctionDef) and item.name.value == function
    ]
    if len(candidates) != 1:
        raise MaskingError("CST function identity is ambiguous")
    index, definition = candidates[0]
    changed = 0

    def mask_param(param):
        nonlocal changed
        if not isinstance(param, cst.Param) or param.name.value != symbol:
            return param
        if param.annotation is None:
            raise MaskingError("CST target annotation is missing")
        changed += 1
        return param.with_changes(annotation=None)

    params = definition.params
    new_params = params.with_changes(
        posonly_params=tuple(map(mask_param, params.posonly_params)),
        params=tuple(map(mask_param, params.params)),
        kwonly_params=tuple(map(mask_param, params.kwonly_params)),
        star_arg=mask_param(params.star_arg),
        star_kwarg=mask_param(params.star_kwarg),
    )
    if changed != 1:
        raise MaskingError(f"Expected exactly one CST edit; got {changed}")
    body = list(module.body)
    body[index] = definition.with_changes(params=new_params)
    masked = module.with_changes(body=tuple(body)).bytes

    after = parse_source(masked)
    _, after_target = select_target(after, function, symbol)
    if after_target.annotation is not None or after_target.type_comment is not None:
        raise MaskingError("Target still has an annotation")
    target.annotation = None
    if ast_shape(before) != ast_shape(after):
        raise MaskingError("AST changed beyond the selected annotation")
    return masked


def sample_identity(row: dict) -> str:
    fields = ("repo_id", "commit", "dataset_path", "function_qname", "symbol_name")
    return hashlib.sha256(json.dumps(
        [row[key] for key in fields], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def validate_audit_row(row: dict, source: bytes) -> None:
    """Reject stale source/target coordinates or an inconsistent audit label."""
    if row["target_kind"] != "parameter":
        raise MaskingError("Only parameter targets are supported")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", row["commit"]):
        raise MaskingError("Invalid commit SHA")
    node, target = select_target(parse_source(source), row["function_qname"], row["symbol_name"])
    actual_location = (node.lineno, target.lineno, target.col_offset)
    audited_location = (row["source_function_line"], row["source_parameter_line"],
                        row["source_parameter_col_utf8"])
    if actual_location != audited_location:
        raise MaskingError("Source location differs from audit; rerun alignment")
    actual = ast.unparse(target.annotation) if target.annotation is not None else None
    normalized = basic_type(actual)
    if (actual != row["source_annotation"] or normalized is None
            or normalized != row["label_normalized"]
            or normalized != basic_type(row["dataset_label"])):
        raise MaskingError("Source annotation differs from verified label")


def process_row(row: dict, output_dir: Path):
    source = Path(row["source_path"]).read_bytes()
    validate_audit_row(row, source)
    sample_id = sample_identity(row)
    masked = mask_parameter(source, row["function_qname"], row["symbol_name"])
    _, target = select_target(parse_source(masked), row["function_qname"], row["symbol_name"])
    path = output_dir / "masked_sources" / f"{sample_id}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(masked)
    input_row = {
        "sample_id": sample_id,
        "repo_id": row["repo_id"],
        "commit": row["commit"],
        "dataset_path": row["dataset_path"],
        "masked_source_path": str(path),
        "function_qname": row["function_qname"],
        "symbol_name": row["symbol_name"],
        "target_kind": "parameter",
        "masked_parameter_line": target.lineno,
        "masked_parameter_col_utf8": target.col_offset,
        "masking_mode": "single_target",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "masked_sha256": hashlib.sha256(masked).hexdigest(),
    }
    label_row = {"sample_id": sample_id, "label_normalized": row["label_normalized"]}
    return input_row, label_row


def run_masking(audit: Path, output_dir: Path, min_matched: int = 20) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen = set()
    # Manifests are regenerated each run. Stale unreferenced source files
    # are harmless; only input_manifest.jsonl defines the sample set.
    with (audit.open(encoding="utf-8") as rows,
          (output_dir / "input_manifest.jsonl").open("w", encoding="utf-8") as inputs,
          (output_dir / "labels.jsonl").open("w", encoding="utf-8") as labels,
          (output_dir / "failures.jsonl").open("w", encoding="utf-8") as failures):
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("alignment_status") != "matched":
                stats["alignment_skipped"] += 1
                continue
            stats["matched_seen"] += 1
            try:
                sample_id = sample_identity(row)
                if sample_id in seen:
                    raise MaskingError("Duplicate sample identity")
                seen.add(sample_id)
                input_row, label_row = process_row(row, output_dir)
            except (OSError, ValueError, KeyError, SyntaxError,
                    cst.ParserSyntaxError, cst.CSTValidationError) as error:
                stats["failed"] += 1
                failure = {"repo_id": row.get("repo_id"),
                           "function_qname": row.get("function_qname"),
                           "symbol_name": row.get("symbol_name"), "error": str(error)}
                failures.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print(f"FAIL {failure}")
                continue
            inputs.write(json.dumps(input_row, ensure_ascii=False) + "\n")
            labels.write(json.dumps(label_row, ensure_ascii=False) + "\n")
            stats["masked"] += 1
            print(f"MASKED {row['repo_id']} {row['function_qname']}::{row['symbol_name']}")
    ok = stats["masked"] >= min_matched and stats["failed"] == 0
    summary = {"matched_seen": stats["matched_seen"], "masked": stats["masked"],
               "failed": stats["failed"], "alignment_skipped": stats["alignment_skipped"],
               "min_matched": min_matched, "passed": ok, "output_dir": str(output_dir)}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== MASKING SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("data/interim/parameter_alignment_audit.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim/masking"))
    parser.add_argument("--min-matched", type=int, default=20)
    args = parser.parse_args()
    if args.min_matched < 1:
        parser.error("--min-matched must be positive")
    if not run_masking(args.audit, args.output_dir, args.min_matched):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
