import ast
import glob
import os


def test_no_amp_autocast_in_codebase():
    root = os.path.join(os.path.dirname(__file__), "..", "ictc_volth")
    banned = {"autocast", "GradScaler"}
    violations = []
    for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        with open(path) as f:
            source = f.read()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in banned:
                violations.append(f"{os.path.relpath(path, root)}:{node.lineno} uses {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in banned:
                violations.append(f"{os.path.relpath(path, root)}:{node.lineno} uses {node.attr}")
    assert not violations, "Low-precision paths found:\n" + "\n".join(violations)


def test_no_half_precision_dtypes_in_codebase():
    root = os.path.join(os.path.dirname(__file__), "..", "ictc_volth")
    banned = {"float16", "bfloat16", "half"}
    violations = []
    for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        with open(path) as f:
            source = f.read()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in banned:
                violations.append(f"{os.path.relpath(path, root)}:{node.lineno} uses {node.attr}")
    assert not violations, "Half-precision dtype found:\n" + "\n".join(violations)
