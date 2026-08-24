import os
from typing import Optional

from .keyword_search import InvertedIndex
from .query_enhancement import enhance_query
from .reranking import rerank
from .search_utils import (
    DEFAULT_ALPHA,
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    SEARCH_MULTIPLIER,
    format_search_result,
    load_movies,
)
from .semantic_search import ChunkedSemanticSearch


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        else:
            self.idx.load()

    def _bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        if not self.idx.docmap:
            self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        pool = max(limit * SEARCH_MULTIPLIER, limit)
        bm25_results = self._bm25_search(query, pool)
        semantic_results = self.semantic_search.search_chunks(query, pool)
        combined = combine_search_results(bm25_results, semantic_results, alpha)
        return combined[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        pool = max(limit * SEARCH_MULTIPLIER, limit)
        bm25_results = self._bm25_search(query, pool)
        semantic_results = self.semantic_search.search_chunks(query, pool)
        fused = rrf_combine_search_results(bm25_results, semantic_results, k)
        return fused[:limit]


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
        return [1.0] * len(scores)
    return [(score - min_score) / (max_score - min_score) for score in scores]


def normalize_search_results(results: list[dict]) -> list[dict]:
    scores = [result.get("score", 0.0) for result in results]
    normalized = normalize_scores(scores)
    for i, result in enumerate(results):
        result["normalized_score"] = normalized[i]
    return results


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = DEFAULT_ALPHA) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def combine_search_results(
    bm25_results: list[dict],
    semantic_results: list[dict],
    alpha: float = DEFAULT_ALPHA,
) -> list[dict]:
    bm25_normalized = normalize_search_results(bm25_results)
    semantic_normalized = normalize_search_results(semantic_results)
    combined_scores: dict = {}

    for result in bm25_normalized:
        doc_id = result["id"]
        combined_scores.setdefault(
            doc_id,
            {
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            },
        )
        combined_scores[doc_id]["bm25_score"] = max(
            combined_scores[doc_id]["bm25_score"], result.get("normalized_score", 0.0)
        )
        combined_scores[doc_id]["title"] = result["title"]
        combined_scores[doc_id]["document"] = result.get("document", "")

    for result in semantic_normalized:
        doc_id = result["id"]
        combined_scores.setdefault(
            doc_id,
            {
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            },
        )
        combined_scores[doc_id]["semantic_score"] = max(
            combined_scores[doc_id]["semantic_score"],
            result.get("normalized_score", 0.0),
        )
        if not combined_scores[doc_id]["document"]:
            combined_scores[doc_id]["document"] = result.get("document", "")

    hybrid_results = []
    for doc_id, data in combined_scores.items():
        score_value = hybrid_score(data["bm25_score"], data["semantic_score"], alpha)
        hybrid_results.append(
            format_search_result(
                doc_id=doc_id,
                title=data["title"],
                document=data["document"],
                score=score_value,
                bm25_score=data["bm25_score"],
                semantic_score=data["semantic_score"],
            )
        )
    return sorted(hybrid_results, key=lambda x: x["score"], reverse=True)


def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


def rrf_combine_search_results(
    bm25_results: list[dict], semantic_results: list[dict], k: int = 60
) -> list[dict]:
    doc_data: dict = {}

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        doc_data.setdefault(
            doc_id,
            {
                "id": doc_id,
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            },
        )
        doc_data[doc_id]["bm25_rank"] = rank
        doc_data[doc_id]["rrf_score"] += rrf_score(rank, k)

    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result["id"]
        doc_data.setdefault(
            doc_id,
            {
                "id": doc_id,
                "title": result["title"],
                "document": result.get("document", ""),
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            },
        )
        doc_data[doc_id]["semantic_rank"] = rank
        doc_data[doc_id]["rrf_score"] += rrf_score(rank, k)
        if not doc_data[doc_id]["document"]:
            doc_data[doc_id]["document"] = result.get("document", "")

    results = []
    for data in doc_data.values():
        results.append(
            format_search_result(
                doc_id=data["id"],
                title=data["title"],
                document=data["document"],
                score=data["rrf_score"],
                bm25_rank=data["bm25_rank"],
                semantic_rank=data["semantic_rank"],
            )
        )
    return sorted(results, key=lambda x: x["score"], reverse=True)


def weighted_search_command(
    query: str, alpha: float = DEFAULT_ALPHA, limit: int = DEFAULT_SEARCH_LIMIT
) -> dict:
    movies = load_movies()
    searcher = HybridSearch(movies)
    results = searcher.weighted_search(query, alpha, limit)
    return {
        "original_query": query,
        "query": query,
        "alpha": alpha,
        "results": results,
    }


def rrf_search_command(
    query: str,
    k: int = RRF_K,
    enhance: Optional[str] = None,
    rerank_method: Optional[str] = None,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> dict:
    movies = load_movies()
    searcher = HybridSearch(movies)

    original_query = query
    enhanced_query = None
    if enhance:
        enhanced_query = enhance_query(query, method=enhance)
        query = enhanced_query

    search_limit = limit * SEARCH_MULTIPLIER if rerank_method else limit
    results = searcher.rrf_search(query, k, search_limit)

    reranked = False
    if rerank_method:
        results = rerank(query, results, method=rerank_method, limit=limit)
        reranked = True

    return {
        "original_query": original_query,
        "enhanced_query": enhanced_query,
        "enhance_method": enhance,
        "query": query,
        "k": k,
        "rerank_method": rerank_method,
        "reranked": reranked,
        "results": results,
    }
