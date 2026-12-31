import ast
from typing import Tuple

import numpy as np
import pandas as pd

from engine.primitives import PRIMITIVE_COLUMNS

ALLOWED_COLS = set(PRIMITIVE_COLUMNS)


class DSLValidationError(ValueError):
    pass


def _validate_node(node: ast.AST, stats: dict) -> None:
    if isinstance(node, ast.Expression):
        _validate_node(node.body, stats)
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.Add, ast.Sub, ast.Mult, ast.Div)):
            raise DSLValidationError(f"Disallowed operator: {type(node.op).__name__}")
        _validate_node(node.left, stats)
        _validate_node(node.right, stats)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.Invert, ast.USub)):
            raise DSLValidationError(f"Disallowed unary op: {type(node.op).__name__}")
        _validate_node(node.operand, stats)
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise DSLValidationError("Chained comparisons are not allowed; use (&) explicitly.")
        if not isinstance(node.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)):
            raise DSLValidationError(f"Disallowed comparison: {type(node.ops[0]).__name__}")
        _validate_node(node.left, stats)
        _validate_node(node.comparators[0], stats)
    elif isinstance(node, ast.Name):
        if node.id not in ALLOWED_COLS:
            raise DSLValidationError(f"Unknown primitive column: '{node.id}'")
        stats["cols"].add(node.id)
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float, bool)):
            raise DSLValidationError(f"Disallowed constant type: {type(node.value).__name__}")
        if not isinstance(node.value, bool) and node.value not in (0, 1, -1):
            stats["numeric_params"] += 1
    else:
        raise DSLValidationError(f"Disallowed AST node: {type(node).__name__}")


def validate_dsl(expr: str, max_numeric_params: int = 5) -> Tuple[ast.Expression, int]:
    """Validates a DSL rule string and returns (compiled_ast, active_numeric_param_count)."""
    cleaned = expr.strip().replace(" and ", " & ").replace(" or ", " | ")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise DSLValidationError(f"Syntax error: {exc}") from exc

    stats = {"cols": set(), "numeric_params": 0}
    _validate_node(tree, stats)
    if not stats["cols"]:
        raise DSLValidationError("DSL must reference at least one primitive column.")
    if stats["numeric_params"] > max_numeric_params:
        raise DSLValidationError(f"Too many numeric thresholds ({stats['numeric_params']} > {max_numeric_params}).")
    return tree, stats["numeric_params"]


def eval_dsl_mask(expr: str, df: pd.DataFrame, max_numeric_params: int = 5) -> np.ndarray:
    tree, _ = validate_dsl(expr, max_numeric_params=max_numeric_params)
    env = {col: df[col].to_numpy() for col in ALLOWED_COLS if col in df.columns}
    code = compile(tree, "<dsl>", "eval")
    with np.errstate(invalid="ignore", divide="ignore"):
        res = eval(code, {"__builtins__": {}}, env)
    arr = np.asarray(res, dtype=bool)
    if arr.shape != (len(df),):
        raise DSLValidationError("DSL expression did not evaluate to a bar-aligned boolean mask.")
    return arr
