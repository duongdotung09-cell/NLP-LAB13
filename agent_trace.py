"""Agent trace: ghi lại từng bước Action -> Observation của agent để kiểm tra agent đã làm gì.

Mỗi trace là một dict (một dòng trong traces.jsonl):
{task_id, config, question, steps: [{step, action, arguments, observation, ok, error_type,
 llm_ms, tool_ms, raw}], final_answer, stop_reason, metrics}
"""

import json

OBS_PREVIEW = 300  # số ký tự observation lưu trong trace


class AgentTrace:
    def __init__(self, question, task_id=None, config=None):
        self.data = {"task_id": task_id, "config": config, "question": question, "steps": [],
                     "final_answer": None, "stop_reason": None, "metrics": {}}

    def add_step(self, action, observation=None, llm_ms=0.0, tool_ms=0.0, raw=None):
        step = {"step": len(self.data["steps"]) + 1}
        if action["type"] == "tool":
            step.update(action=action.get("tool"), arguments=action.get("arguments"))
            step.update(ok=observation.get("ok"), error_type=observation.get("error_type"),
                        observation=preview(observation))
        elif action["type"] == "final":
            step.update(action="final", answer=action.get("answer"))
            if action.get("format") == "text":  # final answer viết bằng văn bản thường, không theo JSON
                step["format"] = "text"
        else:
            step.update(action="invalid", raw=raw, observation=preview(observation))
        step.update(llm_ms=round(llm_ms, 1), tool_ms=round(tool_ms, 1))
        self.data["steps"].append(step)

    def finish(self, answer, stop_reason, metrics):
        self.data.update(final_answer=answer, stop_reason=stop_reason, metrics=metrics)
        return self.data


def preview(observation, n=OBS_PREVIEW):
    if observation is None:
        return None
    if observation.get("ok"):
        out = observation["output"]
        if isinstance(out, list):  # kết quả retrieve: giữ doc_id, score và đầu đoạn văn
            out = [{k: (v[:120] if k == "text" else v) for k, v in h.items() if k in ("doc_id", "chunk_id", "score", "text")}
                   if isinstance(h, dict) else h for h in out]
        s = json.dumps(out, ensure_ascii=False)
    else:
        s = "ERROR: " + observation.get("error", "")
    return s if len(s) <= n else s[:n] + " ..."


def format_trace(trace):
    """In trace theo mẫu của Phần P."""
    lines = ["Step 0", "Input:", json.dumps(trace["question"], ensure_ascii=False), ""]
    for s in trace["steps"]:
        lines.append(f"Step {s['step']}")
        lines.append("Action:")
        if s["action"] == "final":
            lines += ["final", "", "Answer:", str(s.get("answer"))]
        elif s["action"] == "invalid":
            lines += [f"invalid output: {s.get('raw')!r}", "", "Observation:", str(s.get("observation"))]
        else:
            args = ", ".join(json.dumps(v, ensure_ascii=False) for v in (s.get("arguments") or {}).values()) \
                if isinstance(s.get("arguments"), dict) else json.dumps(s.get("arguments"))
            lines += [f"{s['action']}({args})", "", "Observation:", str(s.get("observation"))]
        lines.append("")
    if trace["stop_reason"] != "final":
        lines.append(f"Stopped: {trace['stop_reason']} -> {trace['final_answer']}")
    return "\n".join(lines)


def save_traces(traces, path):
    with open(path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


def load_traces(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
