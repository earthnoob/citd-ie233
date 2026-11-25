"""Pinned source recovery helpers, compatible with the M0 audit.

Only downloads source as bytes; never imports or executes recovered code.
The original PoC module in an existing repository can be kept instead.
"""
import ast
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

DATASET_ROOT = Path('data/raw/ManyTypes4PyDataset-v0.7')
PROJECT_JSON = DATASET_ROOT / 'processed_projects_clean/dtgoitiatelegram-bot-test.json'
SPEC_FILE = DATASET_ROOT / 'ManyTypes4PyDataset.spec'
SOURCE_DIR = Path('data/raw/recovered_sources')


def find_commit(repo_id: str) -> str:
    expected = f'https://github.com/{repo_id}'
    with SPEC_FILE.open(encoding='utf-8') as file:
        for line in file:
            parts = line.split()
            if len(parts) != 2:
                continue
            url, commit = parts
            if url.rstrip('/').removesuffix('.git').casefold() == expected.casefold():
                if not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
                    raise ValueError('Invalid commit SHA')
                return commit
    raise LookupError(f'Repository not found: {repo_id}')


def recover_source(repo_id: str, commit: str, dataset_path: str) -> Path:
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo_id) or any(p in {'.', '..'} for p in repo_id.split('/')):
        raise ValueError('Invalid repository ID')
    if not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
        raise ValueError('Invalid commit SHA')
    prefix = f'repos/{repo_id}/'
    if not dataset_path.startswith(prefix):
        raise ValueError(f'Unexpected path: {dataset_path}')
    relative = PurePosixPath(dataset_path.removeprefix(prefix))
    if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.py':
        raise ValueError('Invalid source path')
    destination = SOURCE_DIR / repo_id / commit / relative
    if destination.is_file():
        return destination
    url = f'https://raw.githubusercontent.com/{repo_id}/{commit}/{quote(str(relative))}'
    with urlopen(url, timeout=30) as response:
        content = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    temporary.write_bytes(content)
    temporary.replace(destination)
    return destination


def inspect_annotations(source_path: Path):
    tree = ast.parse(source_path.read_bytes(), filename=str(source_path))
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        args += [a for a in (node.args.vararg, node.args.kwarg) if a is not None]
        for arg in args:
            if arg.annotation is not None:
                print(f'Line {arg.lineno}: {node.name}::{arg.arg} -> {ast.unparse(arg.annotation)}')
                count += 1
    print(f'Annotated parameters: {count}')
    return count


def inspect_json_functions(record):
    funcs = record.get('funcs', [])
    print(f'Function container: {type(funcs).__name__}; Number of entries: {len(funcs)}')
    sample = list(funcs.items())[:2] if isinstance(funcs, dict) else funcs[:2]
    print(json.dumps(sample, indent=2, ensure_ascii=False)[:4000])


def main():
    project = json.loads(PROJECT_JSON.read_text(encoding='utf-8'))
    repo, record = next(iter(project.items()))
    commit = find_commit(repo)
    print(f'Repository: {repo}\nCommit: {commit}')
    recovered = failed = total = 0
    for path, item in record['src_files'].items():
        print(f'\n=== {path} ===')
        try:
            source = recover_source(repo, commit, path)
            print(f'Recovered: {source}')
            total += inspect_annotations(source)
            recovered += 1
            inspect_json_functions(item)
        except (OSError, ValueError, SyntaxError) as exc:
            failed += 1
            print(f'FAILED: {exc}')
    print(f'\n=== SUMMARY ===\nSuccessfully recovered and parsed: {recovered}\nFailed: {failed}\nAnnotated parameters: {total}')


if __name__ == '__main__':
    main()
