
import argparse
import json
import tarfile

from collections import Counter
from pathlib import Path, PurePosixPath


def load_inventory(path: Path) -> list[str]:
    """Read file paths from the archive inventory."""
    return [
        line.strip().removeprefix("./")
        for line in path.read_text().splitlines()
        if line.strip() and not line.endswith("/")
    ]


def summarize_json(value, depth=0, max_depth=3):
    """Inspect JSON structure without printing entire records."""
    indent = "  " * depth

    if isinstance(value, dict):
        keys = list(value.keys())

        print(f"{indent}dict ({len(keys)} keys)")
        print(f"{indent}keys: {keys[:15]}")

        if depth < max_depth:
            for key in keys[:3]:
                print(f"{indent}  [{key}]")
                summarize_json(value[key], depth + 1, max_depth)

    elif isinstance(value, list):
        print(f"{indent}list ({len(value)} items)")

        if value and depth < max_depth:
            summarize_json(value[0], depth + 1, max_depth)

    elif isinstance(value, str):
        print(f"{indent}str: {value[:150]!r}")

    else:
        print(f"{indent}{type(value).__name__}: {value!r}")


def inspect_inventory(files: list[str]) -> set[str]:
    """Report archive statistics and select files for inspection."""
    extensions = Counter(
        PurePosixPath(name).suffix for name in files
    )

    groups = Counter()
    samples = {}
    selected = set()

    print("\n=== FILE COUNTS ===")

    for extension, count in extensions.most_common():
        print(f"{extension or '(no extension)'}: {count}")

    print("\n=== ROOT FILES AND SPEC FILES ===")

    for name in files:
        path = PurePosixPath(name)

        if len(path.parts) == 2 or path.suffix == ".spec":
            print(name)

            if path.name in {"README.md", "dataset_split.csv"}:
                selected.add(name)

            if path.suffix == ".spec":
                selected.add(name)

        group = path.parent.name

        if (
            group.startswith("processed_projects")
            and path.suffix == ".json"
        ):
            groups[group] += 1
            samples.setdefault(group, name)

    print("\n=== PROJECT GROUPS ===")

    for group, count in groups.items():
        print(f"{group}: {count} JSON files")
        selected.add(samples[group])

    return selected


def inspect_archive(archive: Path, selected: set[str]):
    """Read selected archive members without extracting files."""
    remaining = set(selected)

    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("./")

            if name not in remaining or not member.isfile():
                continue

            print(f"\n=== {name} ===")
            print(f"Size: {member.size:,} bytes")

            file = tar.extractfile(member)

            if file is None:
                continue

            with file:
                if name.endswith(".json"):
                    # Avoid loading unusually large project files.
                    if member.size > 32 * 1024 * 1024:
                        print("Skipped: JSON file exceeds 32 MiB.")
                    else:
                        summarize_json(json.load(file))
                else:
                    content = file.read(8192).decode(
                        "utf-8", errors="replace"
                    )
                    print("\n".join(content.splitlines()[:15]))

            remaining.remove(name)

            if not remaining:
                break

    if remaining:
        print("\nMissing selected files:", sorted(remaining))


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the ManyTypes4Py dataset archive."
    )

    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)

    args = parser.parse_args()

    files = load_inventory(args.inventory)
    selected = inspect_inventory(files)

    inspect_archive(args.archive, selected)


if __name__ == "__main__":
    main()
