"""Load verified graph artifacts, split grouped samples and encode train-only vocabularies."""
import ast
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path

import numpy as np

BASE_EDGES = {'SYNTAX_CHILD', 'DECLARES'}
SEMANTIC_EDGES = {'PARAM_OF', 'USED_AT', 'WRITTEN_AT', 'ASSIGNED_FROM'}
NODE_KINDS = {'syntax', 'expression', 'occurrence', 'identifier', 'parameter', 'variable', 'function'}
# Fixed, label-independent blacklist. Only a conservative summary is retained.
TYPE_WORDS = re.compile(r'\b(?:str|string|int|integer|float|double|bool|boolean|dict|dictionary|mapping|bytes|byte|list|tuple|set|complex|any|none|optional|union|type|typing|sequence|iterable|callable)\b', re.I)
PAD, UNK = '<PAD>', '<UNK>'
NAME_WIDTH, DOC_WIDTH = 8, 32


def jsonl(path):
    records = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            key = row['sample_id']
            if key in records:
                raise ValueError(f'Duplicate sample_id in {path}: {key}')
            records[key] = row
    return records


def words(value):
    # Separate snake_case, camelCase and acronym boundaries; discard punctuation.
    value = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', value)
    value = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', value)
    return re.findall(r'[a-z0-9]+', value.lower())


def safe_docstring(source, function, target):
    module = ast.parse(source, type_comments=True)
    matches = [n for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function]
    if len(matches) != 1:
        raise ValueError(f'Ambiguous function: {function}')
    fn = matches[0]
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    args += [a for a in (fn.args.vararg, fn.args.kwarg) if a is not None]
    found = [a for a in args if a.arg == target]
    if len(found) != 1 or found[0].annotation is not None or found[0].type_comment or fn.type_comment:
        raise ValueError('Target missing or annotation/type comment still present')
    doc = ast.get_docstring(fn, clean=True)
    if not doc:
        return ''
    # First paragraph only, stop at conventional field/section markers.
    lines = []
    for line in doc.splitlines():
        line = line.strip()
        if not line or line.startswith((':', '@', '---')) or re.match(r'^(args|arguments|parameters|returns?|raises|yields|types?|examples?|attributes|notes|see also|references)\s*:?(?:\s|$)', line, re.I):
            break
        lines.append(line)
    summary = ' '.join(lines)
    # Drop whole summary if it names the target or common type words. This is
    # deliberately lossy and is NOT a proof of absence of all label leakage.
    if TYPE_WORDS.search(summary) or re.search(r'(?<!\w)' + re.escape(target) + r'(?!\w)', summary, re.I):
        return ''
    return summary


def load_samples(root):
    root = Path(root)
    gm = jsonl(root / 'data/interim/program_graphs/graph_manifest.jsonl')
    im = jsonl(root / 'data/interim/masking/input_manifest.jsonl')
    labels = jsonl(root / 'data/interim/masking/labels.jsonl')
    if set(gm) != set(im) or set(gm) != set(labels):
        raise ValueError('Graph/input/label manifests differ; inspect Notebook 01 outputs first')
    records = []
    for sid, m in gm.items():
        inp = im[sid]
        for key in ('repo_id', 'commit', 'dataset_path', 'function_qname', 'symbol_name', 'target_kind'):
            if m[key] != inp[key]:
                raise ValueError(f'Manifest mismatch: {sid} {key}')
        source = (root / inp['masked_source_path']).read_bytes()
        if hashlib.sha256(source).hexdigest() != inp['masked_sha256']:
            raise ValueError(f'Masked source hash mismatch: {sid}')
        graph = json.loads((root / m['graph_path']).read_text(encoding='utf-8'))
        nodes, edges, target = graph['nodes'], graph['edges'], graph['target_node_id']
        if graph['schema_version'] != 1 or [n['id'] for n in nodes] != list(range(len(nodes))):
            raise ValueError(f'Invalid graph schema: {sid}')
        if (not 0 <= target < len(nodes) or target != m['target_node_id'] or
            nodes[target]['kind'] != 'parameter' or nodes[target]['name'] != m['symbol_name'] or
            len(nodes) != m['num_nodes'] or len(edges) != m['num_edges']):
            raise ValueError(f'Graph identity mismatch: {sid}')
        if any(n['kind'] not in NODE_KINDS for n in nodes):
            raise ValueError(f'Unknown node kind: {sid}')
        if any(e['type'] not in BASE_EDGES | SEMANTIC_EDGES or not 0 <= e['source'] < len(nodes) or not 0 <= e['target'] < len(nodes) for e in edges):
            raise ValueError(f'Invalid edge: {sid}')
        doc = safe_docstring(source, m['function_qname'], m['symbol_name'])
        records.append(dict(sample_id=sid, repo_id=m['repo_id'], function=m['function_qname'],
                            target=m['symbol_name'], source_sha256=inp['source_sha256'],
                            label=labels[sid]['label_normalized'], graph=graph, doc=doc))
    return records


def choose_classes(records, min_count=10):
    counts = Counter(r['label'] for r in records)
    classes = sorted(c for c, n in counts.items() if n >= min_count)
    if len(classes) < 6:
        raise ValueError('Fewer than 6 eligible classes: Top-5 would be weak/trivial. Collect more examples or explicitly revise the task.')
    return [r for r in records if r['label'] in classes], classes, counts


def grouped_split(records, classes, seed=42, trials=4000):
    # Merge repositories sharing exact original file content. This preserves
    # repo-disjointness and guards exact cross-repo source duplicates.
    parent = {r['repo_id']: r['repo_id'] for r in records}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for r in records:
        key = r.get('source_sha256')
        if key:
            prior = first.setdefault(key, r['repo_id'])
            a, b = find(prior), find(r['repo_id'])
            if a != b:
                parent[b] = a
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[find(r['repo_id'])].append(i)
    keys = sorted(groups)
    ci = {c: i for i, c in enumerate(classes)}
    mat = np.zeros((len(keys), len(classes)), dtype=int)
    for j, key in enumerate(keys):
        for i in groups[key]:
            mat[j, ci[records[i]['label']]] += 1
    coverage = (mat > 0).sum(axis=0)
    if len(keys) < 3 or np.any(coverage < 3):
        raise ValueError(f'Cannot place every class into three disjoint groups: {dict(zip(classes, coverage.tolist()))}. Collect more data from different repositories.')
    rng = np.random.default_rng(seed)
    ratios = np.array([.70, .15, .15])
    n_val = max(1, round(len(keys) * .15))
    n_test = n_val
    total = mat.sum(axis=0)
    best = None
    for _ in range(trials):
        perm = rng.permutation(len(keys))
        chunks = [perm[n_val+n_test:], perm[:n_val], perm[n_val:n_val+n_test]]
        counts = np.stack([mat[p].sum(axis=0) for p in chunks])
        if np.any(counts == 0):
            continue
        size_error = np.abs(counts.sum(axis=1) / total.sum() - ratios).sum()
        class_error = np.abs(counts / total[None, :] - ratios[:, None]).mean()
        score = size_error + class_error
        if best is None or score < best[0]:
            best = score, chunks
    if best is None:
        raise ValueError('No split with all classes in all partitions found. Increase trials or collect more samples from different repositories.')
    split = {name: sorted(i for j in chunk for i in groups[keys[j]])
             for name, chunk in zip(('train','val','test'), best[1])}
    assert len(set().union(*(set(v) for v in split.values()))) == len(records)
    for a, b in [('train','val'), ('train','test'), ('val','test')]:
        assert not ({records[i]['repo_id'] for i in split[a]} & {records[i]['repo_id'] for i in split[b]})
        assert not ({records[i]['source_sha256'] for i in split[a]} & {records[i]['source_sha256'] for i in split[b]})
    return split


def make_vocab(tokens, min_freq=1, max_size=16000):
    counts = Counter(tokens)
    entries = sorted((t for t, c in counts.items() if c >= min_freq and t not in (PAD, UNK)), key=lambda t: (-counts[t], t))
    return {t: i for i, t in enumerate([PAD, UNK] + entries[:max_size-2])}


def fit_vocab(train):
    nodes = [n for r in train for n in r['graph']['nodes']]
    return {
        'name': make_vocab(w for n in nodes for w in words(n['name'] or n['token'])),
        'doc': make_vocab(w for r in train for w in words(r['doc'])),
        'kind': make_vocab(n['kind'] for n in nodes),
        'syntax': make_vocab(n['syntax_type'] for n in nodes),
    }


def pad_tokens(tokens, vocab, width):
    ids = [vocab.get(t, 1) for t in tokens[:width]]
    return ids + [0] * (width - len(ids))


def edge_pairs(graph, semantic):
    allowed = BASE_EDGES | SEMANTIC_EDGES if semantic else BASE_EDGES
    # PyG GatedGraphConv does not learn separate parameters per edge type.
    # Collapse relation duplicates and add reverse edges for incoming messages.
    pairs = {(e['source'], e['target']) for e in graph['edges'] if e['type'] in allowed}
    return sorted(pairs | {(t, s) for s, t in pairs})
