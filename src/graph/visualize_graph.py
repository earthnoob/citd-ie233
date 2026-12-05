"""Export up to three target-centered program graph examples as Graphviz DOT.

This module uses only the Python standard library. Render with Graphviz dot.
A large graph is displayed as an induced neighborhood, not a full graph.
"""
from collections import defaultdict, deque
import json

from src.scale.notebook_vi import EDGES, node_labels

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


def to_dot(graph, title, max_nodes=35, *, selected=None):
    if selected is None:
        selected = neighborhood(graph, max_nodes)
    caption = f'{title} | {len(selected)}/{len(graph["nodes"])} đỉnh được hiển thị'
    lines = ['digraph ProgramGraph {', '  rankdir=LR;', '  graph [bgcolor="white", fontname="sans-serif", labelloc="t", fontsize=14];',
             f'  label={q(caption)};', '  node [shape=box, style="rounded,filled", fillcolor="#f4f6f9", fontname="sans-serif", fontsize=10];',
             '  edge [fontname="sans-serif", fontsize=8];']
    for node in graph['nodes']:
        i = node['id']
        if i not in selected:
            continue
        kind, syntax, token = node_labels(node)
        label = f'{i}: {kind}\n{syntax}'
        if token:
            label += f'\n{token[:45]}'
        extra = ', fillcolor="#fef3c7", color="#b45309", penwidth=2' if i == graph['target_node_id'] else ''
        lines.append(f'  n{i} [label={q(label)}{extra}];')
    for edge in graph['edges']:
        s, t, relation = edge['source'], edge['target'], edge['type']
        if s in selected and t in selected:
            lines.append(f'  n{s} -> n{t} [label={q(EDGES[relation])}, color={q(COLORS[relation])}];')
    lines.append('}')
    return '\n'.join(lines) + '\n'
