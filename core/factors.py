"""Bounded, past-only factor expressions; no Python code is executed.

Grammar: ``open/close/volume/amount``, finite numeric constants, ``+ - * /``,
unary ``+ -``, ``lag(x, n)``, ``mean(x, n)``, ``std(x, n)``, ``rank(x)``.
Windows are positional integer literals in [1, 252]. Rolling windows include
this row, require all observations, and std uses ddof=0. Lag shifts by actual
input rows, not calendar days. Rank is ascending, average-tie percentile rank
across the supplied symbols on each date, excluding missing values. No operator
fills missing observations. Nonfinite inputs or arithmetic results become NaN;
nonfinite constants and scalar computations are rejected at compile time.

Limits: 2,048 source characters, 128 Python AST nodes, AST depth 16 (Expression
root at depth zero), 504 cumulative past rows, and 128 weighted operations.
A field/constant costs zero; panel arithmetic/unary/lag cost one, mean/std four,
rank eight. Costs count every occurrence, including repeated panel subexpressions.
Each evaluation permits at most 1,000,000 date-symbol cells and 100,000,000
weighted cell-operations (at least one operation is charged). Limits precede
execution. The caller controls the as-of cutoff and eligible symbol pool.

Keys normalize syntax, redundant parentheses, unary plus, equivalent numeric
literals and finite constant arithmetic; they do not prove algebraic equivalence.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
import operator
from typing import Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


MAX_EXPRESSION_LENGTH = 2048
MAX_AST_NODES = 128
MAX_AST_DEPTH = 16
MAX_WINDOW = 252
MAX_LOOKBACK = 504
MAX_COST = 128
MAX_CELLS = 1_000_000
MAX_CELL_OPERATIONS = 100_000_000
_FIELDS = frozenset({"open", "close", "volume", "amount"})
ZH_FIELDS = {"开": "open", "收": "close", "量": "volume", "额": "amount"}
ALPHA_OPS = {'delay': 'lag', 'ts_mean': 'mean', 'ts_std_dev': 'std', 'rank': 'rank'}
ZH_OPS = {"前值": ("lag", ("序列", "期数")), "均值": ("mean", ("序列", "期数")),
          "波动": ("std", ("序列", "期数")), "横排": ("rank", ("序列",))}


def zh_signature(name):
    return f"{name}({','.join(ZH_OPS[name][1])})"
_BINARY = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub),
           ast.Mult: ("*", operator.mul), ast.Div: ("/", operator.truediv)}


class FactorError(ValueError):
    """An expression or history violates the factor DSL contract."""


class RankSignatureError(FactorError):
    """Only this static DSL diagnostic is exposed to the sampler."""


@dataclass(frozen=True)
class _Node:
    kind: str
    key: str
    children: tuple[_Node, ...] = ()
    value: float | int | str | None = None
    fields: frozenset[str] = frozenset()
    lookback: int = 0
    cost: int = 0


def _constant(value: int | float) -> _Node:
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise FactorError("Numeric constants must be finite") from exc
    if not math.isfinite(number):
        raise FactorError("Numeric constants must be finite")
    if number == 0:
        number = 0.0
    return _Node("constant", repr(number), value=number)


def _bounded(node: _Node) -> _Node:
    if node.lookback > MAX_LOOKBACK:
        raise FactorError(f"Total historical dependency exceeds {MAX_LOOKBACK} rows")
    if node.cost > MAX_COST:
        raise FactorError(f"Expression operation cost exceeds {MAX_COST}")
    return node


def _compile(node: ast.AST) -> _Node:
    if isinstance(node, ast.Name):
        if node.id not in _FIELDS:
            raise FactorError(f"Unknown input field: {node.id}")
        return _Node("field", node.id, value=node.id, fields=frozenset({node.id}))
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise FactorError("Only real numeric constants are allowed")
        return _constant(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = _compile(node.operand)
        if not child.fields:
            return _constant(child.value if isinstance(node.op, ast.UAdd) else -child.value)
        if isinstance(node.op, ast.UAdd):
            return child
        return _bounded(_Node("neg", f"(-{child.key})", (child,),
                              fields=child.fields, lookback=child.lookback,
                              cost=child.cost + 1))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _compile(node.left), _compile(node.right)
        symbol, operation = _BINARY[type(node.op)]
        if not left.fields and not right.fields:
            try:
                return _constant(operation(left.value, right.value))
            except (ZeroDivisionError, OverflowError) as exc:
                raise FactorError("Scalar arithmetic must be finite") from exc
        return _bounded(_Node(symbol, f"({left.key}{symbol}{right.key})", (left, right),
                              fields=left.fields | right.fields,
                              lookback=max(left.lookback, right.lookback),
                              cost=left.cost + right.cost + 1))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in {"lag", "mean", "std", "rank"}:
            raise FactorError("Only lag, mean, std and rank calls are allowed")
        name = node.func.id
        expected = 1 if name == "rank" else 2
        if node.keywords or len(node.args) != expected:
            if name == "rank":
                raise RankSignatureError(
                    f"rank(x) takes exactly one positional expression; got {len(node.args)} positional "
                    f"and {len(node.keywords)} keyword arguments. It ranks stocks on the same day, "
                    "not one stock across time. No window argument: use rank(volume), not rank(volume,30). "
                    "To rank a rolling average across stocks, use rank(mean(volume,30))."
                )
            raise FactorError(f"{name} requires exactly {expected} positional arguments")
        child = _compile(node.args[0])
        if not child.fields:
            raise FactorError(f"{name} requires a panel expression")
        window = None
        if name != "rank":
            literal = node.args[1]
            if (not isinstance(literal, ast.Constant) or type(literal.value) is not int
                    or not 1 <= literal.value <= MAX_WINDOW):
                raise FactorError(f"{name} window must be an integer literal in [1, {MAX_WINDOW}]")
            window = literal.value
        extra_history = window if name == "lag" else window - 1 if name in {"mean", "std"} else 0
        extra_cost = 8 if name == "rank" else 4 if name in {"mean", "std"} else 1
        suffix = "" if window is None else f",{window}"
        return _bounded(_Node(name, f"{name}({child.key}{suffix})", (child,), value=window,
                              fields=child.fields, lookback=child.lookback + extra_history,
                              cost=child.cost + extra_cost))
    raise FactorError(f"Unsupported expression syntax: {type(node).__name__}")


def _finite(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(copy=False)
    finite = np.isfinite(values)
    return frame if finite.all() else frame.where(finite)


def _evaluate(node: _Node, history: Mapping[str, pd.DataFrame]) -> pd.DataFrame | float:
    if node.kind == "constant":
        return node.value
    if node.kind == "field":
        return history[node.value]
    if node.kind in {"+", "-", "*", "/"}:
        left, right = (_evaluate(child, history) for child in node.children)
        operation = {"+": operator.add, "-": operator.sub,
                     "*": operator.mul, "/": operator.truediv}[node.kind]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return _finite(operation(left, right))
    child = _evaluate(node.children[0], history)
    if node.kind == "neg":
        return -child
    if node.kind == "lag":
        return child.shift(node.value)
    if node.kind == "rank":
        return child.rank(axis=1, method="average", pct=True, na_option="keep")
    with np.errstate(invalid="ignore", over="ignore"):
        rolling = child.rolling(node.value, min_periods=node.value)
        result = rolling.mean() if node.kind == "mean" else rolling.std(ddof=0)
        return _finite(result)


@dataclass(frozen=True)
class CompiledFactor:
    """Validated factor; ``lookback`` is the required number of earlier rows."""

    key: str
    required_fields: frozenset[str]
    lookback: int
    cost: int
    _root: _Node = field(repr=False)

    def evaluate(self, history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Evaluate only supplied dates/symbols, preserving both axes exactly.

        Used fields must be real numeric DataFrames with identical sorted unique
        DatetimeIndex and sorted unique string symbol columns. Extra fields are
        ignored, including raw execution-price fields. Inputs are not mutated,
        and the returned panel does not share writable storage with them.
        """
        if not isinstance(history, dict):
            raise FactorError("History must be a dictionary of field panels")
        reference = None
        panels = {}
        for name in sorted(self.required_fields):
            frame = history.get(name)
            if not isinstance(frame, pd.DataFrame):
                raise FactorError(f"Missing DataFrame input: {name}")
            if reference is None:
                reference = frame
                if (not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans
                        or not frame.index.is_unique or not frame.index.is_monotonic_increasing):
                    raise FactorError("History dates must be a sorted unique DatetimeIndex without NaT")
                if (not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns)
                        or not frame.columns.is_monotonic_increasing):
                    raise FactorError("History symbols must be sorted unique strings")
                cells = len(frame.index) * len(frame.columns)
                if cells > MAX_CELLS or cells * max(1, self.cost) > MAX_CELL_OPERATIONS:
                    raise FactorError("History exceeds factor evaluation resource limits")
            elif not (frame.index.equals(reference.index) and frame.columns.equals(reference.columns)):
                raise FactorError("Used field panels must have identical dates and symbols")
            if any(not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype)
                   for dtype in frame.dtypes):
                raise FactorError(f"Input {name} must contain only real numeric columns")
            values = frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            panels[name] = _finite(pd.DataFrame(values, index=frame.index, columns=frame.columns))
        result = _evaluate(self._root, panels)
        return result.copy(deep=True)


def compile_factor(expression: str, *, chinese: bool = False, alpha: bool = False) -> CompiledFactor:
    """Parse and validate the entire DSL expression without eval/exec."""
    if not isinstance(expression, str) or not expression.strip():
        raise FactorError("Factor expression must be a nonempty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise FactorError(f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise FactorError("Invalid factor expression syntax") from exc
    pending = [(tree, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > MAX_AST_NODES or depth > MAX_AST_DEPTH:
            raise FactorError("Expression exceeds AST size or depth limits")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    if alpha:
        if chinese:
            raise ValueError('select one expression language')
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALPHA_OPS:
                    raise FactorError('unknown 类alpha101风格 operator')
                node.func.id = ALPHA_OPS[node.func.id]
    if chinese:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in ZH_OPS:
                    raise FactorError("未知中文算子")
                if node.keywords or len(node.args) != len(ZH_OPS[name][1]):
                    hint = zh_signature(name) + "：只接受所列位置参数。"
                    if name == "横排":
                        raise RankSignatureError(hint + "只比较同日不同股票，不接受窗口；不支持时序排名。")
                    raise FactorError(hint)
            if isinstance(node, ast.Name):
                if node.id in ZH_FIELDS:
                    node.id = ZH_FIELDS[node.id]
                elif node.id in ZH_OPS:
                    node.id = ZH_OPS[node.id][0]
                else:
                    raise FactorError("未知中文词汇")
    root = _compile(tree.body)
    if not root.fields:
        raise FactorError("Factor must depend on at least one market field")
    return CompiledFactor(root.key, root.fields, root.lookback, root.cost, root)
