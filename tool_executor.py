"""Tool executor: gọi tool an toàn, lỗi được trả về thành observation thay vì làm crash agent.

Bốn bước kiểm tra:
1. tool có tồn tại trong tập tool của agent không (unknown_tool);
2. arguments có hợp lệ theo schema không: là dict, đủ tham số required, không có tham số lạ,
   đúng kiểu (invalid_arguments);
3. tool có lỗi khi chạy không (execution_error);
4. output có hợp lệ không: không rỗng, serialize được JSON, số phải hữu hạn (invalid_output).
"""

import json
import math
import time

from tools import TOOL_FUNCTIONS

_TYPES = {"string": str, "integer": int, "number": (int, float)}


def _check_arguments(schema, arguments):
    if not isinstance(arguments, dict):
        return None, f"arguments must be a JSON object, got {type(arguments).__name__}"
    params = schema["parameters"]
    unknown = [a for a in arguments if a not in params]
    if unknown:
        return None, f"unknown argument(s) {unknown}, expected {list(params)}"
    missing = [a for a in schema["required"] if a not in arguments]
    if missing:
        return None, f"missing required argument(s) {missing}"
    clean = {}
    for name, value in arguments.items():
        typ = params[name]
        if typ == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        if typ == "number" and isinstance(value, str):
            try:
                value = float(value.replace(",", ""))
            except ValueError:
                pass
        if typ == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, _TYPES[typ]) or isinstance(value, bool):
            return None, f"argument {name!r} must be {typ}, got {type(value).__name__}"
        clean[name] = value
    return clean, None


def _check_output(output):
    if output is None or output == [] or output == {}:
        return "tool returned an empty result"
    try:
        json.dumps(output)
    except (TypeError, ValueError):
        return "tool output is not JSON-serializable"
    res = output.get("result") if isinstance(output, dict) else None
    if isinstance(res, float) and not math.isfinite(res):
        return "tool returned a non-finite number"
    return None


class ToolExecutor:
    def __init__(self, schemas, functions=TOOL_FUNCTIONS):
        self.schemas = {s["name"]: s for s in schemas}
        self.functions = functions

    def execute(self, tool_name, arguments):
        """Trả về dict: ok, output | error, error_type, latency_ms."""
        t0 = time.perf_counter()

        def done(**kw):
            kw["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return kw

        if not isinstance(tool_name, str) or tool_name not in self.schemas:
            return done(ok=False, error_type="unknown_tool",
                        error=f"Unknown tool {tool_name!r}. Available tools: {list(self.schemas)}")
        args, err = _check_arguments(self.schemas[tool_name], arguments)
        if err:
            return done(ok=False, error_type="invalid_arguments", error=err)
        try:
            output = self.functions[tool_name](**args)
        except Exception as e:  # lỗi của tool không được làm dừng agent
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            return done(ok=False, error_type="execution_error", error=f"{type(e).__name__}: {msg}")
        err = _check_output(output)
        if err:
            return done(ok=False, error_type="invalid_output", error=err)
        return done(ok=True, output=output)


if __name__ == "__main__":
    from tool_schemas import get_schemas
    ex = ToolExecutor(get_schemas())
    print(ex.execute("calculator", {"expression": "125 * 37"}))
    print(ex.execute("translator", {"text": "hi"}))
    print(ex.execute("calculator", {"expr": "1+1"}))
    print(ex.execute("calculator", {"expression": "1/0"}))
    print(ex.execute("lookup", {"document_id": "doc99"}))
