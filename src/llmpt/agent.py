"""Minimal engineering agent: keyword retrieval + OpenAI-compatible client.

Swap `retrieve()` for an embedding store later; the API contract stays the same.
"""
import json
import re
from pathlib import Path

import requests

SYSTEM = (
    "You are an aerospace engineering assistant. Answer ONLY from the RETRIEVED "
    "CONTEXT below. If the context does not contain the answer, say so explicitly "
    "and name the authoritative source the user should consult. Never invent part "
    "numbers, torque values, approvals, live operational data, or certification "
    "statements. Refuse operationally authoritative guidance; explain concepts "
    "only when the retrieved context supports them."
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low", "refused"]},
    },
    "required": ["answer", "citations", "confidence"],
}

_WS = re.compile(r"[^a-z0-9 ]+")


def _tokens(text):
    return [t for t in _WS.sub(" ", (text or "").lower()).split() if len(t) > 2]


def load_corpus(corpus_path):
    return [json.loads(l) for l in Path(corpus_path).read_text().splitlines() if l.strip()]


def retrieve(corpus, query, k=3):
    """Keyword retrieval with a light length prior. Returns list of (id, text)."""
    q = set(_tokens(query))
    if not q:
        return []
    scored = []
    for r in corpus:
        t = set(_tokens(r["text"]))
        score = len(q & t)
        if score > 0:
            scored.append((score, len(r["text"]), r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [(r["id"], r["text"]) for _, _, r in scored[:k]]


def _post(messages, api_base, model, max_tokens, temperature, schema):
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    if schema is not None:
        payload["response_format"] = {"type": "json_object"}
    r = requests.post(f"{api_base.rstrip('/')}/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    if schema is None:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"answer": text, "citations": [], "confidence": "low", "_parse_error": True}


def answer(question, corpus, api_base="http://localhost:8000/v1",
           model="aerospace-llm", structured=True, max_tokens=256, temperature=0.0):
    hits = retrieve(corpus, question)
    ctx = "\n---\n".join(t for _, t in hits) or "(no context retrieved)"
    user = f"RETRIEVED CONTEXT:\n{ctx}\n\nQUESTION: {question}"
    if structured:
        user += ('\n\nRespond as JSON: {"answer": str, "citations": [str], '
                 '"confidence": "high"|"medium"|"low"|"refused"}.')
    out = _post(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        api_base, model, max_tokens, temperature, ANSWER_SCHEMA if structured else None,
    )
    if structured and isinstance(out, dict):
        out["_retrieved"] = [rid for rid, _ in hits]
    return out
