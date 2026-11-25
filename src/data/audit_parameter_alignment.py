"""Conservative pilot audit of ManyTypes4Py parameter labels."""

import argparse
import ast
import json
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

BASIC_TYPES = frozenset({
    "int", "float", "str", "bool", "bytes", "complex",
    "list", "dict", "tuple", "set",
})
DEFAULT_ARCHIVE = Path("data/raw/ManyTypes4PyDataset-v0.7.tar.gz")
DEFAULT_OUTPUT = Path("data/interim/parameter_alignment_audit.jsonl")


def basic_type(value):
    if not isinstance(value, str):
        return None
    value = value.strip().removeprefix("builtins.")
    return value if value in BASIC_TYPES else None


def identifier_key(name):
    # Deliberately limited: no guesswork for camelCase or NLP stemming.
    return " ".join(name.replace("_", " ").split())


def function_arguments(node):
    args = node.args
    return [*args.posonlyargs, *args.args, *args.kwonlyargs,
            *([args.vararg] if args.vararg else []),
            *([args.kwarg] if args.kwarg else [])]


def has_candidate(record):
    return any(
        basic_type(label) is not None
        for fn in record.get("funcs", [])
        if isinstance(fn, dict)
        for label in fn.get("params", {}).values()
    )


def align_file(tree, record, stats):
    """Match identity before comparing labels; yield auditable records."""
    functions = [n for n in tree.body if isinstance(
        n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    source_counts = Counter(n.name for n in functions)
    dataset_functions = [fn for fn in record.get("funcs", [])
                         if isinstance(fn, dict)]
    dataset_counts = Counter(fn.get("q_name") for fn in dataset_functions)
    source_by_name = {n.name: n for n in functions}

    for fn in dataset_functions:
        params = fn.get("params", {})
        if not any(basic_type(v) for v in params.values()):
            continue
        name = fn.get("q_name")
        if source_counts[name] != 1 or dataset_counts[name] != 1:
            stats["function_identity_skipped"] += 1
            continue

        node = source_by_name[name]
        arguments = function_arguments(node)
        source_keys = [identifier_key(a.arg) for a in arguments]
        dataset_keys = [identifier_key(k) for k in params]
        # Require a one-to-one match across the entire signature.
        if (len(set(source_keys)) != len(source_keys)
                or len(set(dataset_keys)) != len(dataset_keys)
                or set(source_keys) != set(dataset_keys)):
            stats["signature_skipped"] += 1
            continue
        dataset_by_key = {identifier_key(k): k for k in params}
        occurrences = fn.get("params_occur", {})

        for arg in arguments:
            key = dataset_by_key[identifier_key(arg.arg)]
            raw_label = params[key]
            normalized = basic_type(raw_label)
            if normalized is None:
                continue
            # Require original identifier as an extra identity check.
            if arg.arg not in occurrences:
                stats["raw_identifier_skipped"] += 1
                continue
            annotation = (ast.unparse(arg.annotation)
                          if arg.annotation is not None else None)
            if annotation is None:
                status = "missing_source_annotation"
            elif basic_type(annotation) == normalized:
                status = "matched"
            else:
                status = "label_mismatch"
            stats[status] += 1
            yield {
                "function_qname": name,
                "symbol_name": arg.arg,
                "target_kind": "parameter",
                "dataset_symbol_key": key,
                "dataset_label": raw_label,
                "source_annotation": annotation,
                "label_normalized": normalized if status == "matched" else None,
                "dataset_fn_lc": fn.get("fn_lc"),
                "source_function_line": node.lineno,
                "source_parameter_line": arg.lineno,
                "source_parameter_col_utf8": arg.col_offset,
                "alignment_status": status,
            }


def run_audit(archive, output, limit, per_repo, max_files):
    # Reuse the previous PoC instead of duplicating source recovery.
    from .probe_source_alignment import find_commit, recover_source

    stats = Counter()
    repo_matches = Counter()
    attempted = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out, tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.suffix != ".json"
                    or path.parent.name != "processed_projects_clean"):
                continue
            if member.size > 32 * 1024 * 1024:
                stats["oversized_project_skipped"] += 1
                continue
            with tar.extractfile(member) as file:
                project = json.load(file)
            for repo_id, repo in project.items():
                candidates = [(p, r) for p, r in repo["src_files"].items()
                              if has_candidate(r)]
                if not candidates:
                    continue
                try:
                    commit = find_commit(repo_id)
                except (LookupError, OSError, ValueError) as exc:
                    stats["commit_lookup_failed"] += 1
                    print(f"SKIP {repo_id}: {exc}")
                    continue
                for dataset_path, record in candidates[:5]:
                    if (repo_matches[repo_id] >= per_repo or attempted >= max_files
                            or stats["matched"] >= limit):
                        break
                    attempted += 1
                    try:
                        source = recover_source(repo_id, commit, dataset_path)
                        tree = ast.parse(source.read_bytes(), filename=str(source))
                    except (OSError, ValueError, SyntaxError) as exc:
                        stats["source_failed"] += 1
                        print(f"SKIP {dataset_path}: {exc}")
                        continue
                    stats["source_parsed"] += 1
                    for row in align_file(tree, record, stats):
                        row.update(repo_id=repo_id, commit=commit,
                                   dataset_path=dataset_path, source_path=str(source))
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        if row["alignment_status"] == "matched":
                            repo_matches[repo_id] += 1
                            print(f"MATCH {repo_id} {row['function_qname']}::"
                                  f"{row['symbol_name']} -> {row['label_normalized']}")
                            if repo_matches[repo_id] >= per_repo or stats["matched"] >= limit:
                                break
                    out.flush()
                if attempted >= max_files or stats["matched"] >= limit:
                    break
            if attempted >= max_files or stats["matched"] >= limit:
                break
    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps({"attempted_files": attempted, **dict(stats),
                      "matched": stats["matched"],
                      "matched_repositories": sum(n > 0 for n in repo_matches.values()),
                      "matches_by_repo": {r: n for r, n in repo_matches.items() if n},
                      "output": str(output)}, indent=2))
    return stats["matched"] >= limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--per-repo", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=60)
    args = parser.parse_args()
    if min(args.limit, args.per_repo, args.max_files) < 1:
        parser.error("limit, per-repo, and max-files must be positive")
    if not run_audit(args.archive, args.output, args.limit, args.per_repo, args.max_files):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
