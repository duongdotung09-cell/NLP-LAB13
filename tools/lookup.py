"""Tool 3 - Document Lookup: tra một document theo document_id (doc01 ... doc72).

Trả về metadata (title, url, số từ) và đoạn mở đầu của document. Khác retrieve ở chỗ
lookup tra cứu chính xác theo id, không tìm kiếm theo nội dung.
"""

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_PATH = os.path.join(ROOT, "data", "documents.jsonl")
SUMMARY_WORDS = 60

_docs = {}


def _load():
    if not _docs:
        with open(DOCS_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    _docs[d["doc_id"]] = d
    return _docs


def normalize_id(document_id):
    """Chấp nhận "doc05", "doc5", "DOC05", "5" -> "doc05"."""
    m = re.fullmatch(r"(?:doc)?_?0*(\d{1,3})", str(document_id).strip().lower())
    return f"doc{int(m.group(1)):02d}" if m else str(document_id)


def lookup(document_id):
    docs = _load()
    doc_id = normalize_id(document_id)
    if doc_id not in docs:
        raise KeyError(f"unknown document_id {document_id!r}, valid ids are doc01 ... doc{len(docs):02d}")
    d = docs[doc_id]
    words = d["text"].split()
    return {"doc_id": doc_id, "title": d["title"], "url": d["metadata"].get("url"),
            "n_words": d["metadata"].get("n_words", len(words)),
            "summary": " ".join(words[:SUMMARY_WORDS]) + (" ..." if len(words) > SUMMARY_WORDS else "")}


if __name__ == "__main__":
    print(lookup("doc01"))
