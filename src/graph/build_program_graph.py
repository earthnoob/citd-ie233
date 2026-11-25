"""Build label-free, function-level program graphs from masked source.

Syntax nodes are a projection of LibCST (not the literal Python AST).
Semantic edges describe scoped variable uses and simple assignments, not
complete interprocedural or control-flow-sensitive data flow.
"""
import argparse
import ast
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re

import libcst as cst
from libcst.metadata import (
    ExpressionContext, ExpressionContextProvider, MetadataWrapper,
    ScopeProvider, FunctionScope,
)

BASE_EDGES = {"SYNTAX_CHILD", "DECLARES"}
SEMANTIC_EDGES = {"PARAM_OF", "USED_AT", "WRITTEN_AT", "ASSIGNED_FROM"}
# Keep semantically useful wrappers; flatten layout-only CST nodes.
WRAPPERS = {"AssignTarget", "Arg", "Element", "StarredElement", "DictElement",
            "StarredDictElement", "SubscriptElement", "Index", "Slice",
            "ComparisonTarget", "CompFor", "CompIf", "Else", "ExceptHandler",
            "ExceptStarHandler", "Finally", "WithItem", "MatchCase"}


class GraphError(ValueError):
    """An invalid, ambiguous or unsupported graph input."""


def all_params(params):
    result = list(params.posonly_params) + list(params.params)
    if isinstance(params.star_arg, cst.Param):
        result.append(params.star_arg)
    result.extend(params.kwonly_params)
    if isinstance(params.star_kwarg, cst.Param):
        result.append(params.star_kwarg)
    return result


def validate_masked_target(source, function_name, symbol_name):
    """Independent AST check: target is uniquely identified and unannotated."""
    tree = ast.parse(source, type_comments=True)
    functions = [n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == function_name]
    if len(functions) != 1:
        raise GraphError("Expected exactly one module-level target function")
    fn = functions[0]
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    args += [p for p in (fn.args.vararg, fn.args.kwarg) if p is not None]
    targets = [p for p in args if p.arg == symbol_name]
    if len(targets) != 1:
        raise GraphError("Expected exactly one target parameter")
    target = targets[0]
    if target.annotation is not None or target.type_comment or fn.type_comment:
        raise GraphError("Target still has a type annotation/comment")
    return target


class ProgramGraphBuilder:
    def __init__(self, source, function_name, symbol_name, max_nodes=2000):
        validate_masked_target(source, function_name, symbol_name)
        wrapper = MetadataWrapper(cst.parse_module(source))
        self.scopes = wrapper.resolve(ScopeProvider)
        self.contexts = wrapper.resolve(ExpressionContextProvider)
        functions = [n for n in wrapper.module.body
                     if isinstance(n, cst.FunctionDef) and n.name.value == function_name]
        if len(functions) != 1:
            raise GraphError("CST function identity is ambiguous")
        self.function = functions[0]
        self.params = all_params(self.function.params)
        target = next((p for p in self.params if p.name.value == symbol_name), None)
        if target is None or target.annotation is not None:
            raise GraphError("CST target missing or annotated")
        self.scope = self.scopes.get(target.name)
        if not isinstance(self.scope, FunctionScope):
            raise GraphError("Cannot resolve target function scope")
        self.local_names = {a.name for a in self.scope.assignments
                            if a.scope is self.scope and a.name.isidentifier()}
        self.param_names = {p.name.value for p in self.params}
        if not self.param_names.issubset(self.local_names):
            raise GraphError("Parameter bindings missing from function scope")
        self.target_name = symbol_name
        self.max_nodes = max_nodes
        self.nodes = []
        self.edges = []
        self.edge_keys = set()
        self.symbols = {}
        self.syntax_ids = {}
        self.assignment_nodes = []
        self.notes = Counter()

    def add_node(self, kind, syntax_type, name="", token=""):
        if len(self.nodes) >= self.max_nodes:
            raise GraphError(f"Graph exceeds max_nodes={self.max_nodes}")
        idx = len(self.nodes)
        self.nodes.append({"id": idx, "kind": kind, "syntax_type": syntax_type,
                           "name": name, "token": token})
        return idx

    def add_edge(self, source, target, relation):
        key = (source, target, relation)
        if key not in self.edge_keys:
            self.edge_keys.add(key)
            self.edges.append({"source": source, "target": target, "type": relation})

    def symbol(self, name):
        if name not in self.symbols:
            kind = "parameter" if name in self.param_names else "variable"
            self.symbols[name] = self.add_node(kind, "Symbol", name, name)
        return self.symbols[name]

    def name_link(self, node, idx, in_body):
        # Ignore keyword/attribute names and identifiers outside this function
        # scope (including shadowing names in comprehensions and lambdas).
        if not in_body or self.scopes.get(node) is not self.scope:
            return
        if node.value not in self.local_names:
            return
        context = self.contexts.get(node)
        if context == ExpressionContext.LOAD:
            self.add_edge(self.symbol(node.value), idx, "USED_AT")
        elif context == ExpressionContext.STORE:
            self.add_edge(self.symbol(node.value), idx, "WRITTEN_AT")

    def project(self, node, parent, in_body):
        """Recursively project the CST: nesting is handled by recursion."""
        if isinstance(node, cst.Annotation):
            # Conservative pilot: no annotation syntax, including non-targets.
            return
        if isinstance(node, (cst.FunctionDef, cst.ClassDef, cst.Lambda)):
            # Root is handled separately. Skip nested scope subtrees for MVP.
            self.notes["nested_scopes_omitted"] += 1
            return
        kind_name = type(node).__name__
        keep = isinstance(node, (cst.BaseExpression, cst.BaseStatement,
                                  cst.BaseSmallStatement)) or kind_name in WRAPPERS
        if keep:
            name = ""
            token = ""
            kind = "syntax"
            if isinstance(node, cst.Name):
                kind = "occurrence" if self.contexts.get(node) in (
                    ExpressionContext.LOAD, ExpressionContext.STORE, ExpressionContext.DEL
                ) else "identifier"
                name = token = node.value
            elif isinstance(node, cst.BaseExpression):
                kind = "expression"
                # No raw expressions, literal text or docstrings: features are
                # structural kinds, identifier names and operator types only.
                operator = getattr(node, "operator", None)
                if isinstance(operator, cst.CSTNode):
                    token = type(operator).__name__
            else:
                operator = getattr(node, "operator", None)
                if isinstance(operator, cst.CSTNode):
                    token = type(operator).__name__
            idx = self.add_node(kind, kind_name, name, token)
            self.syntax_ids[id(node)] = idx
            self.add_edge(parent, idx, "SYNTAX_CHILD")
            if isinstance(node, cst.Name):
                self.name_link(node, idx, in_body)
            if in_body and isinstance(node, (cst.Assign, cst.AnnAssign, cst.AugAssign)):
                self.assignment_nodes.append(node)
            parent = idx
        for child in node.children:
            self.project(child, parent, in_body)

    def add_assignments(self):
        for node in self.assignment_nodes:
            if isinstance(node, cst.Assign):
                targets = [t.target for t in node.targets]
            else:
                targets = [node.target]
            if node.value is None:
                continue
            rhs = self.syntax_ids.get(id(node.value))
            if rhs is None:
                self.notes["assignment_rhs_omitted"] += 1
                continue
            for target in targets:
                if (not isinstance(target, cst.Name)
                        or self.scopes.get(target) is not self.scope
                        or target.value not in self.local_names):
                    self.notes["assignment_targets_unsupported"] += 1
                    continue
                sid = self.symbol(target.value)
                # Direction follows flow of value: expression -> variable.
                self.add_edge(rhs, sid, "ASSIGNED_FROM")
                # += also reads its previous value, although CST marks STORE.
                if isinstance(node, cst.AugAssign):
                    self.add_edge(sid, self.syntax_ids[id(target)], "USED_AT")

    def build(self):
        root = self.add_node("function", "FunctionDef", self.function.name.value,
                             self.function.name.value)
        for param in self.params:
            name = param.name.value
            sid = self.symbol(name)
            decl = self.add_node("syntax", "Param", name, name)
            self.add_edge(root, decl, "SYNTAX_CHILD")
            self.add_edge(sid, decl, "DECLARES")
            self.add_edge(sid, root, "PARAM_OF")
            if param.default is not None:
                self.project(param.default, decl, False)
        self.project(self.function.body, root, True)
        self.add_assignments()
        graph = {"schema_version": 1, "target_node_id": self.symbols[self.target_name],
                 "nodes": self.nodes, "edges": self.edges,
                 "extraction_notes": dict(self.notes)}
        validate_graph(graph)
        return graph


def build_program_graph(source, function_name, symbol_name, max_nodes=2000):
    return ProgramGraphBuilder(source, function_name, symbol_name, max_nodes).build()


def validate_graph(graph):
    nodes, edges = graph["nodes"], graph["edges"]
    ids = [n["id"] for n in nodes]
    if ids != list(range(len(nodes))):
        raise GraphError("Node IDs are not contiguous")
    target = graph["target_node_id"]
    if not 0 <= target < len(nodes) or nodes[target]["kind"] != "parameter":
        raise GraphError("Target node is not a parameter symbol")
    keys = set()
    for edge in edges:
        s, t, typ = edge["source"], edge["target"], edge["type"]
        if not (0 <= s < len(nodes) and 0 <= t < len(nodes)):
            raise GraphError("Edge endpoint out of range")
        if typ not in BASE_EDGES | SEMANTIC_EDGES:
            raise GraphError("Unknown edge type")
        if (s, t, typ) in keys:
            raise GraphError("Duplicate edge")
        keys.add((s, t, typ))
    if not any(s == target and typ == "PARAM_OF" and nodes[t]["kind"] == "function"
               for s, t, typ in keys):
        raise GraphError("Target has no function-parameter edge")


def build_manifest_row(row, output_dir, max_nodes):
    if row["target_kind"] != "parameter" or row["masking_mode"] != "single_target":
        raise GraphError("Unsupported target or masking mode")
    sample_id = row["sample_id"]
    if not re.fullmatch(r"[0-9a-f]{64}", sample_id):
        raise GraphError("Invalid sample ID")
    source = Path(row["masked_source_path"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != row["masked_sha256"]:
        raise GraphError("Masked source checksum mismatch")
    target = validate_masked_target(source, row["function_qname"], row["symbol_name"])
    if (target.lineno, target.col_offset) != (row["masked_parameter_line"],
                                               row["masked_parameter_col_utf8"]):
        raise GraphError("Target position differs from masking manifest")
    graph = build_program_graph(source, row["function_qname"], row["symbol_name"], max_nodes)
    path = output_dir / "graphs" / f"{sample_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {key: row[key] for key in ("sample_id", "repo_id", "commit", "dataset_path",
                                        "function_qname", "symbol_name", "target_kind")}
    result.update(graph_path=str(path), target_node_id=graph["target_node_id"],
                  num_nodes=len(graph["nodes"]), num_edges=len(graph["edges"]))
    return result, graph


def run(manifest, output_dir, min_graphs=20, max_nodes=2000):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts, edge_counts, graphs_with, notes = Counter(), Counter(), Counter(), Counter()
    seen = set()
    with (manifest.open(encoding="utf-8") as inputs,
          (output_dir / "graph_manifest.jsonl").open("w", encoding="utf-8") as outputs,
          (output_dir / "failures.jsonl").open("w", encoding="utf-8") as failures):
        for line in inputs:
            if not line.strip():
                continue
            counts["seen"] += 1
            row = {}
            try:
                row = json.loads(line)
                if row["sample_id"] in seen:
                    raise GraphError("Duplicate sample ID")
                seen.add(row["sample_id"])
                record, graph = build_manifest_row(row, output_dir, max_nodes)
            except (OSError, ValueError, KeyError, SyntaxError, cst.ParserSyntaxError,
                    cst.CSTValidationError, NotImplementedError, RecursionError) as exc:
                counts["failed"] += 1
                failure = {"sample_id": row.get("sample_id"), "error": str(exc)}
                failures.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print("FAIL", failure)
                continue
            outputs.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts["graphs"] += 1
            counts["nodes"] += len(graph["nodes"])
            counts["edges"] += len(graph["edges"])
            per_graph = Counter(e["type"] for e in graph["edges"])
            edge_counts.update(per_graph)
            graphs_with.update(per_graph.keys())
            notes.update(graph["extraction_notes"])
            print(f"GRAPH {row['function_qname']}::{row['symbol_name']} "
                  f"nodes={record['num_nodes']} edges={record['num_edges']}")
    passed = counts["graphs"] >= min_graphs and counts["failed"] == 0
    summary = {"seen": counts["seen"], "graphs": counts["graphs"], "failed": counts["failed"],
               "total_nodes": counts["nodes"], "total_edges": counts["edges"],
               "edge_counts": dict(sorted(edge_counts.items())),
               "graphs_with_edge_type": dict(sorted(graphs_with.items())),
               "extraction_notes": dict(sorted(notes.items())),
               "min_graphs": min_graphs, "passed": passed}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== GRAPH SUMMARY ===\n" + json.dumps(summary, indent=2))
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/interim/masking/input_manifest.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("data/interim/program_graphs"))
    p.add_argument("--min-graphs", type=int, default=20)
    p.add_argument("--max-nodes", type=int, default=2000)
    args = p.parse_args()
    if args.min_graphs < 1 or args.max_nodes < 1:
        p.error("Limits must be positive")
    if not run(args.manifest, args.output_dir, args.min_graphs, args.max_nodes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
