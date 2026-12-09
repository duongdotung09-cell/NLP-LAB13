"""Các tool phụ, chỉ dùng cho Experiment 1 (số lượng tools): python, search, define, word_count, unit_convert.

Tất cả đều an toàn, chỉ đọc dữ liệu local, không ghi file, không gọi mạng.
"""

import math
import re

from .lookup import _load

# ---------------------------------------------------------------- python (Tool 4, optional)

_SAFE_BUILTINS = {"abs": abs, "len": len, "sum": sum, "min": min, "max": max, "round": round, "sorted": sorted,
                  "range": range, "list": list, "int": int, "float": float, "str": str, "pow": pow}


def python(expression):
    """Đánh giá MỘT biểu thức Python với builtins giới hạn (không import, không truy cập thuộc tính ẩn)."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if "__" in expression or re.search(r"\b(import|exec|eval|open|compile|globals|locals)\b", expression):
        raise ValueError("forbidden construct in expression")
    value = eval(expression, {"__builtins__": _SAFE_BUILTINS, "math": math}, {})  # noqa: S307
    return {"expression": expression, "result": value if isinstance(value, (int, str, list)) else round(float(value), 6)}


# ---------------------------------------------------------------- search (tìm theo tiêu đề document)

def search(query):
    """Tìm document có tiêu đề chứa từ khóa của query, trả về doc_id và title (không trả nội dung)."""
    words = set(re.findall(r"[a-z0-9]+", str(query).lower()))
    hits = []
    for d in _load().values():
        tw = set(re.findall(r"[a-z0-9]+", d["title"].lower()))
        overlap = len(words & tw)
        if overlap:
            hits.append((overlap, d["doc_id"], d["title"]))
    hits.sort(key=lambda x: (-x[0], x[1]))
    return [{"doc_id": i, "title": t} for _, i, t in hits[:5]]


# ---------------------------------------------------------------- define (glossary ngắn)

GLOSSARY = {
    "tf-idf": "A weighting scheme that scores a term by its frequency in a document times its inverse document frequency.",
    "bm25": "A ranking function used by search engines to estimate document relevance.",
    "rag": "Retrieval-augmented generation: an LLM answers using retrieved documents.",
    "bert": "A transformer encoder language model pre-trained with masked language modeling.",
    "gpt": "A family of decoder-only transformer language models.",
    "lstm": "A recurrent neural network architecture with gates.",
    "perplexity": "A measure of how well a probability model predicts a sample.",
    "bleu": "A metric for evaluating machine-translated text.",
    "embedding": "A dense vector representation of a word or text.",
    "transformer": "A neural network architecture based on attention.",
}


def define(term):
    key = str(term).strip().lower()
    if key not in GLOSSARY:
        raise KeyError(f"term {term!r} not in glossary")
    return {"term": term, "definition": GLOSSARY[key]}


# ---------------------------------------------------------------- word_count

def word_count(text):
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return {"n_words": len(text.split()), "n_chars": len(text)}


# ---------------------------------------------------------------- unit_convert

_UNITS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
          "ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0,
          "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12}
_GROUP = {"thousand": "count", "million": "count", "billion": "count", "trillion": "count",
          "ms": "time", "s": "time", "min": "time", "h": "time", "kb": "size", "mb": "size", "gb": "size", "tb": "size"}


def unit_convert(value, from_unit, to_unit):
    f, t = str(from_unit).lower(), str(to_unit).lower()
    if f not in _UNITS or t not in _UNITS or _GROUP[f] != _GROUP[t]:
        raise ValueError(f"cannot convert {from_unit} to {to_unit}")
    return {"value": round(float(value) * _UNITS[f] / _UNITS[t], 6), "unit": to_unit}
