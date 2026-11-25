import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.graph.build_program_graph import (
    build_program_graph, build_manifest_row, GraphError, validate_graph,
)


def edges(graph, relation):
    return [e for e in graph['edges'] if e['type'] == relation]


def symbol(graph, name):
    return next(n['id'] for n in graph['nodes']
                if n['kind'] in {'parameter', 'variable'} and n['name'] == name)


class ProgramGraphTests(unittest.TestCase):
    def test_required_edges(self):
        g = build_program_graph(b'def calculate(price, quantity: int):\n    total = price * quantity\n    return total + price\n', 'calculate', 'price')
        p, q, total = (symbol(g, n) for n in ('price', 'quantity', 'total'))
        self.assertEqual(g['target_node_id'], p)
        self.assertEqual(len(edges(g, 'PARAM_OF')), 2)
        self.assertEqual(sum(e['source'] == p for e in edges(g, 'USED_AT')), 2)
        self.assertEqual(sum(e['source'] == q for e in edges(g, 'USED_AT')), 1)
        assignment = next(e for e in edges(g, 'ASSIGNED_FROM') if e['target'] == total)
        self.assertEqual(g['nodes'][assignment['source']]['token'], 'Multiply')
        validate_graph(g)

    def test_nested_binary_operators(self):
        g = build_program_graph('def f(x, y, z):\n    a = (x + y) * z\n    return a\n', 'f', 'x')
        outer = next(n['id'] for n in g['nodes'] if n['token'] == 'Multiply')
        inner = next(n['id'] for n in g['nodes'] if n['token'] == 'Add')
        self.assertIn({'source': outer, 'target': inner, 'type': 'SYNTAX_CHILD'}, g['edges'])
        self.assertTrue(any(e['source'] == outer for e in edges(g, 'ASSIGNED_FROM')))

    def test_scope_and_attribute(self):
        g = build_program_graph('def f(x, obj):\n    def inner(x):\n        return x + 1\n    return obj.x + x\n', 'f', 'x')
        sid = symbol(g, 'x')
        self.assertEqual(sum(e['source'] == sid for e in edges(g, 'USED_AT')), 1)
        self.assertEqual(g['extraction_notes']['nested_scopes_omitted'], 1)

    def test_comprehension_shadowing(self):
        g = build_program_graph('def f(x, xs):\n    return [x for x in xs], x\n', 'f', 'x')
        sid = symbol(g, 'x')
        self.assertEqual(sum(e['source'] == sid for e in edges(g, 'USED_AT')), 1)

    def test_global_binding_not_local(self):
        g = build_program_graph('g = 0\ndef f(x):\n    global g\n    g = x\n    return g\n', 'f', 'x')
        self.assertFalse(any(n['kind'] == 'variable' and n['name'] == 'g' for n in g['nodes']))
        self.assertEqual(len(edges(g, 'ASSIGNED_FROM')), 0)

    def test_assignment_read_write(self):
        g = build_program_graph('def f(x):\n    x += 1\n    y = x\n    return y\n', 'f', 'x')
        sid = symbol(g, 'x')
        self.assertEqual(sum(e['source'] == sid for e in edges(g, 'WRITTEN_AT')), 1)
        self.assertEqual(sum(e['source'] == sid for e in edges(g, 'USED_AT')), 2)
        self.assertEqual(len(edges(g, 'ASSIGNED_FROM')), 2)

    def test_parameter_kinds(self):
        g = build_program_graph('async def f(x, /, y: int, *args, z=1, **kwargs):\n    return x\n', 'f', 'x')
        self.assertEqual(len(edges(g, 'PARAM_OF')), 5)
        self.assertEqual(g['nodes'][g['target_node_id']]['name'], 'x')

    def test_refuse_visible_annotation_and_ambiguous_target(self):
        for source in ('def f(x: int):\n    return x\n',
                       'def f(x): pass\ndef f(x): pass\n'):
            with self.subTest(source=source), self.assertRaises(GraphError):
                build_program_graph(source, 'f', 'x')

    def test_no_annotation_or_docstring_text(self):
        a = 'def f(x, y: SecretType) -> HiddenReturn:\n    """x is a SecretAnswer"""\n    return x + y\n'
        b = 'def f(x, y: AnotherType) -> AnotherReturn:\n    """different text"""\n    return x + y\n'
        g1, g2 = (build_program_graph(s, 'f', 'x') for s in (a, b))
        self.assertEqual(g1, g2)
        self.assertNotIn('Secret', json.dumps(g1))

    def test_assignment_unsupported_target(self):
        g = build_program_graph('def f(x):\n    a, b = x\n    return a\n', 'f', 'x')
        self.assertEqual(len(edges(g, 'ASSIGNED_FROM')), 0)
        self.assertEqual(g['extraction_notes']['assignment_targets_unsupported'], 1)

    def test_manifest_integrity_and_label_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = b'def f(x):\n    return x\n'
            path = root / 'source.py'
            path.write_bytes(source)
            row = {'sample_id': 'a' * 64, 'repo_id': 'org/repo', 'commit': 'a' * 40,
                   'dataset_path': 'repos/org/repo/source.py', 'masked_source_path': str(path),
                   'function_qname': 'f', 'symbol_name': 'x', 'target_kind': 'parameter',
                   'masking_mode': 'single_target', 'masked_sha256': hashlib.sha256(source).hexdigest(),
                   'masked_parameter_line': 1, 'masked_parameter_col_utf8': 6,
                   'label_normalized': 'NOT_A_FEATURE'}
            record, g = build_manifest_row(row, root, 100)
            self.assertTrue(Path(record['graph_path']).is_file())
            self.assertNotIn('NOT_A_FEATURE', json.dumps(g))
            self.assertNotIn('label_normalized', record)
            path.write_bytes(b'def f(x):\n    return 1\n')
            with self.assertRaises(GraphError):
                build_manifest_row(row, root, 100)


if __name__ == '__main__':
    unittest.main()
