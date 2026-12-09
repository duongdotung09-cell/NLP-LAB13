"""Tool 2 - Retriever: retrieval system của LAB 12 (Dense retrieval).

Corpus: 72 bài Wikipedia về NLP/IR/ML (data/documents.jsonl, giống LAB 12).
Chunking: 256 token WordPiece của bge-small-en-v1.5, overlap 32, không cắt giữa từ.
Embedding: BAAI/bge-small-en-v1.5 (chuẩn hóa L2), index FAISS IndexFlatIP (cosine).
Index được build một lần khi gọi retrieve lần đầu, embedding cache ở cache/emb.
"""

import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_PATH = os.path.join(ROOT, "data", "documents.jsonl")
EMB_CACHE = os.path.join(ROOT, "cache", "emb")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CHUNK_SIZE, OVERLAP = 256, 32

_state = {}


def load_documents(path=DOCS_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _tokenizer():
    if "tok" not in _state:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        tok.model_max_length = 10**9
        _state["tok"] = tok
    return _state["tok"]


def chunk_document(doc, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    text = doc["text"]
    offsets = _tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = [i == 0 or s > offsets[i - 1][1] or not text[s].isalnum() or not text[s - 1].isalnum()
              for i, (s, _) in enumerate(offsets)]
    n, chunks, i = len(offsets), [], 0
    while i < n:
        j = min(i + chunk_size, n)
        if j < n:
            while j > i + chunk_size // 2 and not starts[j]:
                j -= 1
        chunks.append({"chunk_id": f"{doc['doc_id']}_chunk{len(chunks):02d}", "doc_id": doc["doc_id"],
                       "title": doc["title"], "text": text[offsets[i][0]:offsets[j - 1][1]].strip()})
        if j >= n:
            break
        nxt = max(j - overlap, i + 1)
        while nxt < j and not starts[nxt]:
            nxt += 1
        i = nxt
    return chunks


def _encoder():
    if "enc" not in _state:
        from sentence_transformers import SentenceTransformer
        import torch
        m = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
        m.max_seq_length = 512
        _state["enc"] = m
    return _state["enc"]


def _embed(texts):
    return _encoder().encode(list(texts), batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False).astype("float32")


def build_index():
    import faiss
    if "index" in _state:
        return _state["index"], _state["chunks"]
    chunks = [c for d in load_documents() for c in chunk_document(d)]
    texts = [f"{c['title']}. {c['text']}" for c in chunks]
    key = hashlib.sha1((EMBED_MODEL + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    path = os.path.join(EMB_CACHE, f"{key}.npy")
    if os.path.exists(path):
        emb = np.load(path)
    else:
        emb = _embed(texts)
        os.makedirs(EMB_CACHE, exist_ok=True)
        np.save(path, emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    _state["index"], _state["chunks"] = index, chunks
    return index, chunks


def retrieve(query, k=3):
    """Top-k chunk liên quan nhất với query: list[{rank, doc_id, title, chunk_id, score, text}]."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    k = int(k)
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10")
    index, chunks = build_index()
    scores, ids = index.search(_embed([QUERY_INSTRUCTION + query]), k)
    return [{"rank": r, "doc_id": chunks[i]["doc_id"], "title": chunks[i]["title"],
             "chunk_id": chunks[i]["chunk_id"], "score": round(float(s), 4), "text": chunks[i]["text"]}
            for r, (s, i) in enumerate(zip(scores[0], ids[0]), 1)]


if __name__ == "__main__":
    import sys
    for hit in retrieve(sys.argv[1] if len(sys.argv) > 1 else "What is TF-IDF?", 3):
        print(hit["rank"], hit["score"], hit["chunk_id"], hit["text"][:120])
