"""Tool schemas: interface giữa LLM và phần mềm.

Mỗi schema gồm name, description, parameters (tên tham số -> kiểu) và required.
Có hai phiên bản description cho 3 tool chính (Experiment 3):
- "B" (mặc định): mô tả chi tiết, nói rõ khi nào dùng và khi nào không dùng.
- "A": mô tả tối thiểu một câu.
TOOLSETS định nghĩa các tập tool cho Experiment 1 (2, 3, 5, 8 tools) và ablation.
"""

import copy
import json

SCHEMAS = {
    "calculator": {
        "name": "calculator",
        "description": ("Use this tool to perform arithmetic calculations such as addition, subtraction, "
                        "multiplication, division, and numerical expressions. Supports ** (power), sqrt(x), "
                        "log(x) (natural log), log10(x), log2(x), exp(x), factorial(n). "
                        "Do not use it for document retrieval."),
        "parameters": {"expression": "string"},
        "required": ["expression"],
    },
    "retrieve": {
        "name": "retrieve",
        "description": ("Search the course documents (72 articles about NLP, information retrieval and machine "
                        "learning) and return the k most relevant passages. Use it for questions about facts, "
                        "definitions, people, dates or numbers stated in the course documents. "
                        "Do not use it for arithmetic or when a document id is given."),
        "parameters": {"query": "string", "k": "integer"},
        "required": ["query"],
    },
    "lookup": {
        "name": "lookup",
        "description": ("Look up one course document by its id (doc01 ... doc72) and return its title, url, "
                        "number of words (n_words) and opening summary. Use it only when the question gives "
                        "a document id."),
        "parameters": {"document_id": "string"},
        "required": ["document_id"],
    },
    "python": {
        "name": "python",
        "description": ("Evaluate one Python expression (math module available, no imports). Use it for list "
                        "operations or computations that are hard to write as a simple formula."),
        "parameters": {"expression": "string"},
        "required": ["expression"],
    },
    "search": {
        "name": "search",
        "description": ("Find course documents whose title matches the query. Returns only document ids and "
                        "titles, not the content."),
        "parameters": {"query": "string"},
        "required": ["query"],
    },
    "define": {
        "name": "define",
        "description": ("Return a one-sentence glossary definition of a common NLP term (tf-idf, bm25, rag, bert, "
                        "gpt, lstm, perplexity, bleu, embedding, transformer)."),
        "parameters": {"term": "string"},
        "required": ["term"],
    },
    "word_count": {
        "name": "word_count",
        "description": "Count the words and characters of a given text.",
        "parameters": {"text": "string"},
        "required": ["text"],
    },
    "unit_convert": {
        "name": "unit_convert",
        "description": ("Convert a value between units of the same kind: thousand/million/billion/trillion, "
                        "ms/s/min/h, KB/MB/GB/TB."),
        "parameters": {"value": "number", "from_unit": "string", "to_unit": "string"},
        "required": ["value", "from_unit", "to_unit"],
    },
}

DESCRIPTIONS_A = {
    "calculator": "A tool for calculations.",
    "retrieve": "A tool for retrieval.",
    "lookup": "A tool for lookup.",
}

TOOLSETS = {
    "2_tools": ["calculator", "retrieve"],
    "3_tools": ["calculator", "retrieve", "lookup"],
    "5_tools": ["calculator", "retrieve", "lookup", "python", "search"],
    "8_tools": ["calculator", "retrieve", "lookup", "python", "search", "define", "word_count", "unit_convert"],
    "retriever_only": ["retrieve"],
    "calculator_only": ["calculator"],
}
DEFAULT_TOOLS = TOOLSETS["3_tools"]


def get_schemas(names=DEFAULT_TOOLS, version="B"):
    out = []
    for n in names:
        s = copy.deepcopy(SCHEMAS[n])
        if version == "A" and n in DESCRIPTIONS_A:
            s["description"] = DESCRIPTIONS_A[n]
        out.append(s)
    return out


def render_tools(schemas):
    """Chuỗi mô tả tools đưa vào system prompt của LLM (mỗi tool một dòng JSON)."""
    return "\n".join(json.dumps({k: s[k] for k in ("name", "description", "parameters")}) for s in schemas)


if __name__ == "__main__":
    print(render_tools(get_schemas()))
