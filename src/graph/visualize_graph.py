"""Export up to three target-centered program graph examples as Graphviz DOT.

This module uses only the Python standard library. Render with Graphviz dot.
A large graph is displayed as an induced neighborhood, not a full graph.
"""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import subprocess
import shutil

COLORS = {'SYNTAX_CHILD': '#a0a7b0', 'DECLARES': '#64748b', 'PARAM_OF': '#2563eb',
          'USED_AT': '#9333ea', 'WRITTEN_AT': '#d97706', 'ASSIGNED_FROM': '#16806a'}


def q(text):
    return json.dumps(str(text), ensure_ascii=False)


def neighborhood(graph, max_nodes):
    target = graph['target_node_id']
    if len(graph['nodes']) <= max_nodes:
        return {n['id'] for n in graph['nodes']}
    neighbors = defaultdict(list)
    for edge in graph['edges']:
        s, t = edge['source'], edge['target']
        # Prioritize semantic links when selecting the illustrative subset.
        priority = 1 if edge['type'] == 'SYNTAX_CHILD' else 0
        neighbors[s].append((priority, t))
        neighbors[t].append((priority, s))
    selected, queue = {target}, deque([target])
    while queue and len(selected) < max_nodes:
        node = queue.popleft()
        for _, other in sorted(neighbors[node]):
            if other not in selected:
                selected.add(other)
                queue.append(other)
                if len(selected) == max_nodes:
                    break
    return selected


def to_dot(graph, title, max_nodes=35):
    selected = neighborhood(graph, max_nodes)
    caption = f'{title} | {len(selected)}/{len(graph["nodes"])} nodes shown'
    lines = ['digraph ProgramGraph {', '  rankdir=LR;', '  graph [bgcolor="white", fontname="sans-serif", labelloc="t", fontsize=14];',
             f'  label={q(caption)};', '  node [shape=box, style="rounded,filled", fillcolor="#f4f6f9", fontname="sans-serif", fontsize=10];',
             '  edge [fontname="sans-serif", fontsize=8];']
    for node in graph['nodes']:
        i = node['id']
        if i not in selected:
            continue
        label = f'{i}: {node["kind"]}\n{node["syntax_type"]}'
        if node['token']:
            label += f'\n{node["token"][:45]}'
        extra = ', fillcolor="#fef3c7", color="#b45309", penwidth=2' if i == graph['target_node_id'] else ''
        lines.append(f'  n{i} [label={q(label)}{extra}];')
    for edge in graph['edges']:
        s, t, relation = edge['source'], edge['target'], edge['type']
        if s in selected and t in selected:
            lines.append(f'  n{s} -> n{t} [label={q(relation)}, color={q(COLORS[relation])}];')
    lines.append('}')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('data/interim/program_graphs/graph_manifest.jsonl'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/figures/program_graphs'))
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--max-nodes', type=int, default=35)
    p.add_argument('--render', action='store_true', help='Render DOT to SVG and PNG if dot is installed')
    args = p.parse_args()
    if args.count < 1 or args.max_nodes < 1:
        p.error('Limits must be positive')
    records = [json.loads(line) for line in args.manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    candidates = []
    for row in records:
        graph = json.loads(Path(row['graph_path']).read_text(encoding='utf-8'))
        relations = {e['type'] for e in graph['edges']}
        coverage = len(relations & {'PARAM_OF', 'USED_AT', 'ASSIGNED_FROM'})
        candidates.append((-coverage, len(graph['nodes']), row['sample_id'], row, graph))
    candidates.sort(key=lambda x: x[:3])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.render and not shutil.which('dot'):
        p.error('Graphviz dot not installed; omit --render to generate DOT only')
    if not candidates:
        p.error('No graphs found')
    for index, (_, _, _, row, graph) in enumerate(candidates[:args.count], 1):
        name = f'{index:02d}_{row["sample_id"][:12]}'
        path = args.output_dir / f'{name}.dot'
        title = f'{row["function_qname"]}::{row["symbol_name"]}'
        path.write_text(to_dot(graph, title, args.max_nodes), encoding='utf-8')
        print(path)
        if args.render:
            for fmt in ('svg', 'png'):
                output = path.with_suffix('.' + fmt)
                subprocess.run(['dot', f'-T{fmt}', str(path), '-o', str(output)], check=True)
                print(output)


if __name__ == '__main__':
    main()
