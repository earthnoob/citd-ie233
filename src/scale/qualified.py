"""Extend selection to direct class methods; reuse the original graph projection."""
import ast
from collections import Counter
import libcst as cst
from libcst.metadata import MetadataWrapper,ScopeProvider,ExpressionContextProvider,FunctionScope
from src.data.audit_parameter_alignment import function_arguments
from src.data.mask_annotations import ast_shape
from src.graph.build_program_graph import ProgramGraphBuilder, GraphError, all_params
from src.model.prepare import safe_docstring
from .collect import ast_functions


def select_ast(tree,q,target):
    fn=dict(ast_functions(tree)).get(q)
    if fn is None: raise GraphError(f'Missing or ambiguous function {q}')
    args=[a for a in function_arguments(fn) if a.arg==target]
    if len(args)!=1: raise GraphError('Target identity mismatch')
    return fn,args[0]


def select_cst(module,q):
    body=module.body; parts=q.split('.')
    for i,name in enumerate(parts):
        matches=[n for n in body if isinstance(n,(cst.ClassDef,cst.FunctionDef)) and n.name.value==name]
        if len(matches)!=1: raise GraphError(f'Ambiguous CST path: {q}')
        node=matches[0]
        if i==len(parts)-1:
            if not isinstance(node,cst.FunctionDef): raise GraphError('Not a function')
            return node
        if not isinstance(node,cst.ClassDef) or not isinstance(node.body,cst.IndentedBlock): raise GraphError('Unsupported enclosing scope')
        body=node.body.body
    raise GraphError('Empty qualified name')


def mask_qualified(source,q,target):
    before=ast.parse(source,type_comments=True); fn,arg=select_ast(before,q,target)
    if arg.annotation is None or arg.type_comment or fn.type_comment: raise GraphError('Cannot mask target')
    module=cst.parse_module(source); selected=select_cst(module,q)
    targets=[p for p in all_params(selected.params) if p.name.value==target]
    if len(targets)!=1 or targets[0].annotation is None: raise GraphError('CST annotation missing')
    selected_param=targets[0]
    class Mask(cst.CSTTransformer):
        def leave_Param(self,original_node,updated_node):
            return updated_node.with_changes(annotation=None) if original_node is selected_param else updated_node
    masked=module.visit(Mask()).bytes
    after=ast.parse(masked,type_comments=True); fn2,arg2=select_ast(after,q,target)
    if arg2.annotation is not None or arg2.type_comment or fn2.type_comment: raise GraphError('Target still annotated')
    arg.annotation=None
    if ast_shape(before)!=ast_shape(after): raise GraphError('Mask changed unrelated syntax')
    return masked,fn2


class QualifiedBuilder(ProgramGraphBuilder):
    # Only target selection is generalized. All node/edge extraction comes from
    # the original ProgramGraphBuilder (same schema and semantics).
    def __init__(self,source,q,target,max_nodes=2000):
        fn,arg=select_ast(ast.parse(source,type_comments=True),q,target)
        if arg.annotation is not None or arg.type_comment or fn.type_comment: raise GraphError('Unmasked target')
        wrapper=MetadataWrapper(cst.parse_module(source))
        self.scopes=wrapper.resolve(ScopeProvider); self.contexts=wrapper.resolve(ExpressionContextProvider)
        self.function=select_cst(wrapper.module,q); self.params=all_params(self.function.params)
        p=next((p for p in self.params if p.name.value==target),None)
        if p is None or p.annotation is not None: raise GraphError('CST target missing or annotated')
        self.scope=self.scopes.get(p.name)
        if not isinstance(self.scope,FunctionScope): raise GraphError('Cannot resolve target scope')
        self.local_names={a.name for a in self.scope.assignments if a.scope is self.scope and a.name.isidentifier()}
        self.param_names={p.name.value for p in self.params}
        if not self.param_names.issubset(self.local_names): raise GraphError('Missing parameter bindings')
        self.target_name=target; self.max_nodes=max_nodes
        self.nodes=[]; self.edges=[]; self.edge_keys=set(); self.symbols={}; self.syntax_ids={}; self.assignment_nodes=[]; self.notes=Counter()


def make_sample(source,q,target,max_nodes=2000):
    try:
        masked,fn=mask_qualified(source,q,target)
        g=QualifiedBuilder(masked,q,target,max_nodes).build()
        # safe_docstring uses a module-level AST selector. An unparsed *masked*
        # function is sufficient for the same docstring filter (not graph input).
        snippet=ast.unparse(fn)
        doc=safe_docstring(snippet,fn.name,target)
        return g,doc,snippet
    except (cst.ParserSyntaxError,cst.CSTValidationError) as e:
        raise GraphError(str(e)) from e
