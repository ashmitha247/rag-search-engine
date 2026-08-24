import json
import re

from sentence_transformers import CrossEncoder

from .llm import complete

CROSS_ENCODER = None


def _get_cross_encoder() -> CrossEncoder:
    global CROSS_ENCODER
    if CROSS_ENCODER is None:
        CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    return CROSS_ENCODER


def _extract_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def llm_rerank_individual(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    scored_docs = []
    for doc in documents:
        prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Give me ONLY the number in your response, no other text or explanation.

Score:"""
        score_text = complete(prompt).strip()
        try:
            score = int(re.search(r"\d+", score_text).group(0))
        except (AttributeError, ValueError):
            score = 0
        scored_docs.append({**doc, "individual_score": score})
    scored_docs.sort(key=lambda x: x["individual_score"], reverse=True)
    return scored_docs[:limit]


def llm_rerank_batch(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    if not documents:
        return []

    doc_map = {}
    doc_list = []
    for doc in documents:
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        doc_list.append(f"{doc_id}: {doc.get('title', '')} - {doc.get('document', '')[:200]}")

    prompt = f"""Rank these movies by relevance to the search query.

Query: "{query}"

Movies:
{chr(10).join(doc_list)}

Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

[75, 12, 34, 2, 1]
"""
    ranking_text = complete(prompt)
    parsed_ids = _extract_json(ranking_text)

    reranked = []
    seen = set()
    for i, doc_id in enumerate(parsed_ids):
        if doc_id in doc_map and doc_id not in seen:
            reranked.append({**doc_map[doc_id], "batch_rank": i + 1})
            seen.add(doc_id)
    for doc in documents:
        if doc["id"] not in seen:
            reranked.append(doc)
    return reranked[:limit]


def cross_encoder_rerank(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    if not documents:
        return []
    pairs = [
        [query, f"{doc.get('title', '')} - {doc.get('document', '')}"] for doc in documents
    ]
    scores = _get_cross_encoder().predict(pairs)
    for doc, score in zip(documents, scores):
        doc["crossencoder_score"] = float(score)
    documents.sort(key=lambda x: x["crossencoder_score"], reverse=True)
    return documents[:limit]


def rerank(
    query: str, documents: list[dict], method: str = "batch", limit: int = 5
) -> list[dict]:
    if method == "individual":
        return llm_rerank_individual(query, documents, limit)
    if method == "batch":
        return llm_rerank_batch(query, documents, limit)
    if method in {"cross_encoder", "cross-encoder"}:
        return cross_encoder_rerank(query, documents, limit)
    return documents[:limit]
