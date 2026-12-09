"""Tool 1 - Calculator: tính một biểu thức số học an toàn (parse AST, không dùng eval).

Hỗ trợ: + - * / // % **, ngoặc, hằng pi, e và các hàm sqrt, log (log tự nhiên, log(x, base)),
ln, log10, log2, exp, abs, round, min, max, pow, factorial.
"""

import ast
import math
import operator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
          "exp": math.exp, "abs": abs, "round": round, "min": min, "max": max, "pow": pow,
          "factorial": math.factorial}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculator(expression):
    """Trả về {"expression", "result"}. Biểu thức không hợp lệ thì raise ValueError."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-").replace("math.", "")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"invalid expression: {expression!r}")
    value = _eval(tree)
    if isinstance(value, float):
        value = round(value, 6)
        if value.is_integer():
            value = int(value)
    return {"expression": expression, "result": value}


if __name__ == "__main__":
    for e in ["125 * 37", "17*29", "log(5000/50)", "0.5 * 128", "2^10", "sqrt(2025)", "factorial(5)"]:
        print(e, "->", calculator(e))
