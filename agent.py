"""Core agent: vòng lặp State -> LLM decision -> Action -> Tool -> Observation -> State update.

Không dùng framework agent. LLM là Qwen2.5-1.5B-Instruct, greedy (temperature = 0), có hai backend:
- hf (mặc định khi có GPU): transformers, float16 trên CUDA. Toàn bộ kết quả trong bài chạy bằng backend này
  trên GPU T4 của Google Colab.
- llamacpp (mặc định khi không có GPU): bản GGUF Q8_0 chạy bằng llama-server, endpoint /v1/chat/completions.
Chọn backend bằng biến môi trường LAB13_BACKEND=hf|llamacpp. LAB13_BACKEND=cache chỉ phát lại cache, không gọi LLM.

Mỗi bước LLM trả về đúng một action dạng JSON:
  {"type": "tool", "tool": "<name>", "arguments": {...}}   -> gọi tool qua ToolExecutor
  {"type": "final", "answer": "..."}                       -> dừng và trả lời
Observation được thêm vào state["history"] và đưa lại cho LLM ở bước sau (dạng message user).

Ngoài agent còn hai hệ thống so sánh: llm_only (System A) và rag (System B, fixed pipeline
Question -> Retrieve -> Generate). Mọi lời gọi LLM được cache ở cache/llm_cache.jsonl kèm latency
và số token đo ở lần chạy đầu, để chạy lại notebook cho cùng kết quả.
"""

import atexit
import hashlib
import json
import os
import subprocess
import time
import urllib.request

from agent_trace import AgentTrace
from tool_executor import ToolExecutor
from tool_schemas import DEFAULT_TOOLS, get_schemas, render_tools

ROOT = os.path.dirname(os.path.abspath(__file__))
LLM_CACHE = os.path.join(ROOT, "cache", "llm_cache.jsonl")
GGUF_REPO, GGUF_FILE = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q8_0.gguf"
HF_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_NAME = "Qwen2.5-1.5B-Instruct"
BACKEND = os.environ.get("LAB13_BACKEND", "")
PORT = int(os.environ.get("LAB13_PORT", "8093"))
DEVICE = os.environ.get("LAB13_DEVICE", "Vulkan0")  # "none" để chạy thuần CPU
THREADS = int(os.environ.get("LAB13_THREADS", "4"))
MAX_TOKENS = 200
OBS_CHARS = 4000  # độ dài tối đa của observation đưa vào prompt (khoảng 3 passage đầy đủ)

SYSTEM_PROMPT = """You are an agent that answers the user's question by calling tools.

Available tools:
{tools}

At each step reply with exactly ONE JSON object and nothing else:
- to call a tool: {{"type": "tool", "tool": "<tool name>", "arguments": {{<argument name>: <value>}}}}
- to finish: {{"type": "final", "answer": "<final answer>"}}

Rules:
- Call one tool per step, then read its observation before deciding the next step.
- Use the tools instead of guessing facts or doing arithmetic in your head.
- If the question has several parts, solve every part before finishing.
- When you have all the information, give the final answer with the facts and numbers you found."""

_server = None
_cache = None


# ---------------------------------------------------------------- LLM client (llama-server)

def _post(path, payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _server_up():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(ctx=8192):
    global _server
    if _server_up():
        return
    from huggingface_hub import hf_hub_download
    gguf = hf_hub_download(GGUF_REPO, GGUF_FILE)
    _server = subprocess.Popen(["llama-server", "-m", gguf, "--port", str(PORT), "-t", str(THREADS), "-c", str(ctx),
                                "--seed", "0", "-np", "1", "--device", DEVICE, "-ngl", "0" if DEVICE == "none" else "99"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(_server.terminate)
    for _ in range(240):
        if _server_up():
            return
        time.sleep(0.5)
    raise RuntimeError("llama-server did not start")


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(LLM_CACHE):
            with open(LLM_CACHE, encoding="utf-8") as f:
                for line in f:
                    e = json.loads(line)
                    _cache[e["key"]] = e
    return _cache


def _backend():
    global BACKEND
    if not BACKEND:
        import torch
        BACKEND = "hf" if torch.cuda.is_available() else "llamacpp"
    return BACKEND


def _chat_llamacpp(messages, max_tokens):
    start_server()
    payload = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, "seed": 0,
               "cache_prompt": True}
    t0 = time.perf_counter()
    r = _post("/v1/chat/completions", payload)
    return {"text": r["choices"][0]["message"]["content"].strip(), "prompt_tokens": r["usage"]["prompt_tokens"],
            "completion_tokens": r["usage"]["completion_tokens"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


_hf = {}


def _chat_hf(messages, max_tokens):
    import torch
    if not _hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _hf["tok"] = AutoTokenizer.from_pretrained(HF_MODEL)
        dtype = torch.float16 if dev == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=dtype)
        except TypeError:  # transformers cũ dùng torch_dtype
            model = AutoModelForCausalLM.from_pretrained(HF_MODEL, torch_dtype=dtype)
        _hf["model"] = model.to(dev).eval()
        _hf["dev"] = dev
    tok, model = _hf["tok"], _hf["model"]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: v.to(_hf["dev"]) for k, v in ids.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.eos_token_id)
    if _hf["dev"] == "cuda":
        torch.cuda.synchronize()
    new = out[0, ids["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(), "prompt_tokens": int(ids["input_ids"].shape[1]),
            "completion_tokens": int(new.shape[0]), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def llm_chat(messages, max_tokens=MAX_TOKENS):
    """Trả về dict(text, prompt_tokens, completion_tokens, latency_ms, cached)."""
    key = hashlib.sha1(json.dumps([LLM_NAME, messages, max_tokens], ensure_ascii=False).encode()).hexdigest()
    cache = _load_cache()
    if key in cache:
        return {**cache[key]["value"], "cached": True}
    if _backend() == "cache":  # chỉ phát lại kết quả đã cache, không sinh mới
        raise RuntimeError("LLM call not in cache (LAB13_BACKEND=cache)")
    value = _chat_hf(messages, max_tokens) if BACKEND == "hf" else _chat_llamacpp(messages, max_tokens)
    value["backend"] = BACKEND
    cache[key] = {"key": key, "value": value}
    os.makedirs(os.path.dirname(LLM_CACHE), exist_ok=True)
    with open(LLM_CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
    return {**value, "cached": False}


# ---------------------------------------------------------------- LLM decision

def format_observation(obs):
    if not obs["ok"]:
        s = json.dumps({"error": obs["error"]}, ensure_ascii=False)
    else:
        out = obs["output"]
        if isinstance(out, list) and out and isinstance(out[0], dict) and "text" in out[0]:  # passages của retrieve
            s = "\n".join(f"[{h['rank']}] ({h['doc_id']}, {h['title']}) {h['text']}" for h in out)
        else:
            s = json.dumps(out, ensure_ascii=False)
    return s[:OBS_CHARS]


def build_messages(state, schemas):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(tools=render_tools(schemas))},
            {"role": "user", "content": f"Question: {state['question']}"}]
    for h in state["history"]:
        msgs.append({"role": "assistant", "content": h["raw"]})
        msgs.append({"role": "user", "content": f"Observation: {format_observation(h['observation'])}"})
    return msgs


def parse_action(text):
    """Output của LLM -> action chuẩn {"type": "tool"|"final"|"invalid", ...}.

    Giống quy ước của function calling: reply là văn bản thường (không có JSON action) được coi là
    final answer. Chỉ reply bắt đầu như JSON nhưng hỏng mới là invalid.
    """
    start = text.find("{")
    try:  # lấy JSON object đầu tiên, bỏ phần model viết thêm phía sau (ví dụ ```, "Observation: ...")
        obj, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        if text.lstrip().startswith(("{", "```")) or not text.strip():
            return {"type": "invalid", "reason": "not valid JSON"}
        return {"type": "final", "answer": text.strip(), "format": "text"}
    typ = obj.get("type")
    if typ == "final" or (typ is None and "answer" in obj):
        if "answer" not in obj:
            return {"type": "invalid", "reason": "final action without answer"}
        return {"type": "final", "answer": str(obj["answer"])}
    if "tool" in obj or typ == "tool":
        return {"type": "tool", "tool": obj.get("tool"), "arguments": obj.get("arguments", {})}
    if isinstance(typ, str):  # model ghi tên tool vào trường type
        return {"type": "tool", "tool": typ, "arguments": obj.get("arguments", {})}
    return {"type": "invalid", "reason": "missing type"}


def llm_decide(state, schemas):
    r = llm_chat(build_messages(state, schemas))
    action = parse_action(r["text"])
    return action, r


def _clean_raw(action, text):
    """Message assistant lưu vào history: chỉ giữ action đã parse, không giữ phần model viết thừa."""
    if action["type"] == "tool":
        return json.dumps({"type": "tool", "tool": action["tool"], "arguments": action["arguments"]}, ensure_ascii=False)
    return text


# ---------------------------------------------------------------- agent loop

def agent(question, tools=DEFAULT_TOOLS, max_steps=5, version="B", task_id=None, config=None):
    """Agent tối thiểu theo khung của đề. Trả về trace (dict) chứa final_answer, steps và metrics."""
    t_start = time.perf_counter()
    schemas = get_schemas(tools, version)
    executor = ToolExecutor(schemas)
    state = {"question": question, "history": []}
    trace = AgentTrace(question, task_id, config)
    m = {"n_llm_calls": 0, "n_tool_calls": 0, "n_tool_errors": 0, "n_invalid": 0, "prompt_tokens": 0,
         "completion_tokens": 0, "t_llm_ms": 0.0, "t_tool_ms": 0.0, "_llm_wall_ms": 0.0}

    def finish(answer, reason):
        m["n_steps"] = len(trace.data["steps"])
        m["t_llm_ms"], m["t_tool_ms"] = round(m["t_llm_ms"], 1), round(m["t_tool_ms"], 1)
        m["t_other_ms"] = round(_other_ms(t_start, m), 1)
        m["t_total_ms"] = round(m["t_llm_ms"] + m["t_tool_ms"] + m["t_other_ms"], 1)
        return trace.finish(answer, reason, m)

    for step in range(max_steps):
        action, r = llm_decide(state, schemas)  # LLM decision
        m["n_llm_calls"] += 1
        m["prompt_tokens"] += r["prompt_tokens"]
        m["completion_tokens"] += r["completion_tokens"]
        m["t_llm_ms"] += r["latency_ms"]
        m["_llm_wall_ms"] += 0.0 if r["cached"] else r["latency_ms"]

        if action["type"] == "final":  # Action = STOP
            trace.add_step(action, llm_ms=r["latency_ms"])
            return finish(action["answer"], "final")

        if action["type"] == "tool":  # Action -> Tool -> Observation
            obs = executor.execute(action["tool"], action["arguments"])
            m["n_tool_calls"] += 1
            m["n_tool_errors"] += not obs["ok"]
            m["t_tool_ms"] += obs["latency_ms"]
        else:  # output không parse được thành action: báo lỗi cho LLM ở bước sau
            m["n_invalid"] += 1
            obs = {"ok": False, "error_type": "invalid_action",
                   "error": f"Invalid reply ({action['reason']}). Reply with one JSON object as instructed."}
        trace.add_step(action, obs, llm_ms=r["latency_ms"], tool_ms=obs.get("latency_ms", 0.0), raw=r["text"])
        state["history"].append({"action": action, "raw": _clean_raw(action, r["text"]), "observation": obs})  # state update

    return finish("Agent stopped: maximum steps reached.", "max_steps")


def _other_ms(t_start, m):
    """T_other = thời gian ngoài LLM và tool (dựng prompt, parse, ghi trace), đo trực tiếp ở lần chạy hiện tại."""
    wall = (time.perf_counter() - t_start) * 1000
    return max(wall - m.pop("_llm_wall_ms", 0.0) - m["t_tool_ms"], 0.0)


# ---------------------------------------------------------------- System A và System B

def llm_only(question, task_id=None, config="llm_only"):
    t_start = time.perf_counter()
    trace = AgentTrace(question, task_id, config)
    r = llm_chat([{"role": "system", "content": "You are a helpful assistant. Answer the question concisely."},
                  {"role": "user", "content": question}])
    trace.add_step({"type": "final", "answer": r["text"]}, llm_ms=r["latency_ms"])
    m = {"n_llm_calls": 1, "n_tool_calls": 0, "n_tool_errors": 0, "n_invalid": 0,
         "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
         "t_llm_ms": r["latency_ms"], "t_tool_ms": 0.0, "n_steps": 1,
         "_llm_wall_ms": 0.0 if r["cached"] else r["latency_ms"]}
    m["t_other_ms"] = round(_other_ms(t_start, m), 1)
    m["t_total_ms"] = round(m["t_llm_ms"] + m["t_other_ms"], 1)
    return trace.finish(r["text"], "final", m)


RAG_PROMPT = """Answer the question using the context passages below. Answer concisely.

Context:
{context}

Question: {question}"""


def rag(question, k=3, task_id=None, config="rag"):
    """Fixed pipeline: Question -> Retrieve -> Generate (luôn đúng hai bước, không có lựa chọn tool)."""
    t_start = time.perf_counter()
    trace = AgentTrace(question, task_id, config)
    obs = ToolExecutor(get_schemas(["retrieve"])).execute("retrieve", {"query": question, "k": k})
    trace.add_step({"type": "tool", "tool": "retrieve", "arguments": {"query": question, "k": k}}, obs,
                   tool_ms=obs["latency_ms"])
    r = llm_chat([{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": RAG_PROMPT.format(context=format_observation(obs), question=question)}])
    trace.add_step({"type": "final", "answer": r["text"]}, llm_ms=r["latency_ms"])
    m = {"n_llm_calls": 1, "n_tool_calls": 1, "n_tool_errors": int(not obs["ok"]), "n_invalid": 0,
         "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
         "t_llm_ms": r["latency_ms"], "t_tool_ms": obs["latency_ms"], "n_steps": 2,
         "_llm_wall_ms": 0.0 if r["cached"] else r["latency_ms"]}
    m["t_other_ms"] = round(_other_ms(t_start, m), 1)
    m["t_total_ms"] = round(m["t_llm_ms"] + m["t_tool_ms"] + m["t_other_ms"], 1)
    return trace.finish(r["text"], "final", m)


if __name__ == "__main__":
    import sys

    from agent_trace import format_trace
    q = sys.argv[1] if len(sys.argv) > 1 else "According to the course documents, what is TF-IDF, and calculate 0.5 * 128?"
    t = agent(q)
    print(format_trace(t))
    print(t["metrics"])
