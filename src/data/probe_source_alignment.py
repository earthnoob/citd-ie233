
import ast
import json
import re

from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen


DATASET_ROOT = Path(
    "data/raw/ManyTypes4PyDataset-v0.7"
)

PROJECT_JSON = (
    DATASET_ROOT
    / "processed_projects_clean"
    / "dtgoitiatelegram-bot-test.json"
)

SPEC_FILE = DATASET_ROOT / "ManyTypes4PyDataset.spec"
SOURCE_DIR = Path("data/raw/recovered_sources")


def find_commit(repo_id: str) -> str:
    """Find the original commit SHA of a repository."""

    expected_url = f"https://github.com/{repo_id}"

    with SPEC_FILE.open(encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) != 2:
                continue

            url, commit = parts
            url = url.rstrip("/").removesuffix(".git")

            if url.casefold() == expected_url.casefold():
                if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
                    raise ValueError("Invalid commit SHA")

                return commit

    raise LookupError(f"Repository not found: {repo_id}")


def recover_source(
    repo_id: str,
    commit: str,
    dataset_path: str,
) -> Path:
    """Download a Python file at its original commit."""

    prefix = f"repos/{repo_id}/"

    if not dataset_path.startswith(prefix):
        raise ValueError(f"Unexpected path: {dataset_path}")

    relative_path = PurePosixPath(
        dataset_path.removeprefix(prefix)
    )

    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("Invalid source path")

    url = (
        "https://raw.githubusercontent.com/"
        f"{repo_id}/{commit}/{quote(str(relative_path))}"
    )

    destination = (
        SOURCE_DIR / repo_id / commit / relative_path
    )

    if destination.exists():
        return destination

    with urlopen(url, timeout=30) as response:
        content = response.read()

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)

    return destination


def inspect_annotations(source_path: Path):
    """Print explicit parameter annotations from Python AST."""

    tree = ast.parse(
        source_path.read_bytes(),
        filename=str(source_path),
    )

    count = 0

    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue

        arguments = (
            node.args.posonlyargs
            + node.args.args
            + node.args.kwonlyargs
        )

        if node.args.vararg:
            arguments.append(node.args.vararg)

        if node.args.kwarg:
            arguments.append(node.args.kwarg)

        for argument in arguments:
            if argument.annotation is None:
                continue

            annotation = ast.unparse(argument.annotation)

            print(
                f"Line {argument.lineno}: "
                f"{node.name}::{argument.arg} -> {annotation}"
            )

            count += 1

    print(f"Annotated parameters: {count}")
    return count


def inspect_json_functions(file_record: dict):
    """Display representative function records."""

    functions = file_record.get("funcs", [])

    print(f"Function container: {type(functions).__name__}")
    print(f"Number of entries: {len(functions)}")

    if isinstance(functions, dict):
        sample = list(functions.items())[:2]
    elif isinstance(functions, list):
        sample = functions[:2]
    else:
        sample = functions

    print(
        json.dumps(
            sample,
            indent=2,
            ensure_ascii=False,
        )[:4000]
    )


def main():
    project = json.loads(
        PROJECT_JSON.read_text(encoding="utf-8")
    )

    repo_id, repo_record = next(iter(project.items()))
    commit = find_commit(repo_id)

    print(f"Repository: {repo_id}")
    print(f"Commit: {commit}")

    recovered = 0
    failed = 0
    total_annotations = 0

    for dataset_path, record in repo_record["src_files"].items():
        print(f"\n=== {dataset_path} ===")

        try:
            source_path = recover_source(
                repo_id,
                commit,
                dataset_path,
            )

            print(f"Recovered: {source_path}")

            total_annotations += inspect_annotations(source_path)
            recovered += 1

            print("\n--- Dataset JSON functions ---")
            inspect_json_functions(record)

        except (OSError, ValueError, SyntaxError) as error:
            failed += 1
            print(f"FAILED: {error}")

    print("\n=== SUMMARY ===")
    print(f"Successfully recovered and parsed: {recovered}")
    print(f"Failed: {failed}")
    print(f"Annotated parameters: {total_annotations}")


if __name__ == "__main__":
    main()
