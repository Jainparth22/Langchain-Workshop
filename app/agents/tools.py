"""The two tools the Responder may call. Both only read."""

from __future__ import annotations

import ast
import operator

from langchain_core.tools import tool

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"abs": abs, "round": round, "min": min, "max": max}


def safe_eval(expression: str) -> float:
    """Arithmetic only. The expression is parsed, never passed to eval()."""
    if len(expression) > 200:
        raise ValueError("expression too long")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e12):
                raise ValueError("power too large")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and not node.keywords):
            return _FUNCTIONS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError("only arithmetic is allowed")

    return walk(ast.parse(expression, mode="eval").body)


@tool
def calculate(expression: str) -> str:
    """Do arithmetic, e.g. "(4820 - 4110) / 4110 * 100". Use for every derived figure. No commas or symbols."""
    return ""  # executed by the Responder node


@tool
def search_documents(query: str) -> str:
    """Search the indexed documents again when the given sources do not contain a needed fact."""
    return ""  # executed by the Responder node


TOOLS = [calculate, search_documents]


def run_calculation(expression: str) -> str:
    try:
        return f"{expression} = {round(safe_eval(expression), 4)}"
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        return f"Calculation error: {exc}"
