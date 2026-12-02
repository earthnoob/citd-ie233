"""Parameter identity and syntax checks used during corpus collection."""
import ast

CLASSES = ('bool', 'bytes', 'dict', 'float', 'int', 'str')


def basic_type(value):
    if not isinstance(value, str):
        return None
    value = value.strip().removeprefix("builtins.")
    return value if value in CLASSES else None


def identifier_key(name):
    # Deliberately limited: no guesswork for camelCase or NLP stemming.
    return " ".join(name.replace("_", " ").split())


def function_arguments(node):
    args = node.args
    return [*args.posonlyargs, *args.args, *args.kwonlyargs,
            *([args.vararg] if args.vararg else []),
            *([args.kwarg] if args.kwarg else [])]


def ast_shape(tree: ast.Module) -> str:
    # Line shifts after removing multiline annotations are legitimate.
    # TypeIgnore.lineno is an AST field rather than a location attribute.
    for ignore in tree.type_ignores:
        ignore.lineno = 0
    return ast.dump(tree, include_attributes=False)
