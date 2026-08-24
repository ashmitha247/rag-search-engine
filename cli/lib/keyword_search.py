import math
import os
import pickle
from collections import Counter, defaultdict

from nltk.stem import PorterStemmer

from .search_utils import (
    BM25_B,
    BM25_K1,
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    TITLE_BOOST,
    format_search_result,
    load_movies,
    load_stopwords,
    preprocess_text,
)

STEMMER = PorterStemmer()


def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = [token for token in text.split() if token]
    stopwords = set(load_stopwords())
    filtered = [token for token in tokens if token not in stopwords]
    return [STEMMER.stem(token) for token in filtered]


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = defaultdict(set)
        self.term_frequencies: dict[int, Counter] = defaultdict(Counter)
        self.docmap: dict[int, dict] = {}
        self.doc_lengths: dict[int, int] = {}
        self.title_term_frequencies: dict[int, Counter] = defaultdict(Counter)
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")
        self.title_term_frequencies_path = os.path.join(
            CACHE_DIR, "title_term_frequencies.pkl"
        )

    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            doc_id = int(movie["id"])
            title = movie.get("title", "")
            description = movie.get("description", "")
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{title} {description}")
            title_tokens = tokenize_text(title)
            self.title_term_frequencies[doc_id] = Counter(title_tokens)

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(dict(self.index), f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(dict(self.term_frequencies), f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)
        with open(self.title_term_frequencies_path, "wb") as f:
            pickle.dump(dict(self.title_term_frequencies), f)

    def load(self) -> None:
        with open(self.index_path, "rb") as f:
            self.index = defaultdict(set, pickle.load(f))
        with open(self.docmap_path, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_frequencies_path, "rb") as f:
            self.term_frequencies = defaultdict(Counter, pickle.load(f))
        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)
        if os.path.exists(self.title_term_frequencies_path):
            with open(self.title_term_frequencies_path, "rb") as f:
                self.title_term_frequencies = defaultdict(Counter, pickle.load(f))

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        self.doc_lengths[doc_id] = len(tokens)
        self.term_frequencies[doc_id] = Counter(tokens)
        for token in set(tokens):
            self.index[token].add(doc_id)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list[int]:
        tokens = tokenize_text(term)
        postings: set[int] = set()
        for token in tokens:
            postings |= self.index.get(token, set())
        return sorted(postings)

    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise ValueError("Term frequency can only be retrieved for single tokens.")
        return int(self.term_frequencies[doc_id][tokens[0]])

    def get_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise ValueError("IDF can only be calculated for single tokens.")
        token = tokens[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.index.get(token, set()))
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_tfidf(self, doc_id: int, term: str) -> float:
        return self.get_tf(doc_id, term) * self.get_idf(term)

    def get_bm25_idf(self, term: str) -> float:
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise ValueError("BM25-IDF can only be calculated for single tokens.")
        token = tokens[0]
        doc_count = len(self.docmap)
        df = len(self.index.get(token, set()))
        return math.log((doc_count - df + 0.5) / (df + 0.5) + 1.0)

    def get_bm25_tf(
        self,
        doc_id: int,
        term: str,
        k1: float = BM25_K1,
        b: float = BM25_B,
        is_title: bool = False,
    ) -> float:
        if is_title:
            tokens = tokenize_text(term)
            if len(tokens) != 1:
                raise ValueError("BM25 TF can only be retrieved for single tokens.")
            tf = float(self.title_term_frequencies[doc_id][tokens[0]])
        else:
            tf = float(self.get_tf(doc_id, term))
        avg_doc_length = self.__get_avg_doc_length()
        doc_length = self.doc_lengths.get(doc_id, 0)
        length_norm = 1.0
        if avg_doc_length > 0:
            length_norm = 1 - b + b * (doc_length / avg_doc_length)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        body_score = self.get_bm25_tf(doc_id, term, k1, b) * self.get_bm25_idf(term)
        title_tf = self.get_bm25_tf(doc_id, term, k1, b, is_title=True)
        title_score = title_tf * self.get_bm25_idf(term) * TITLE_BOOST
        return body_score + title_score

    def bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        query_tokens = tokenize_text(query)
        scores: dict[int, float] = {}
        candidate_ids: set[int] = set()
        for token in query_tokens:
            candidate_ids |= self.index.get(token, set())

        for doc_id in candidate_ids:
            score = 0.0
            for token in query_tokens:
                score += self.bm25(doc_id, token)
            scores[doc_id] = score

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results = []
        for doc_id, score in ranked[:limit]:
            doc = self.docmap[doc_id]
            results.append(
                format_search_result(
                    doc_id=doc["id"],
                    title=doc["title"],
                    document=doc.get("description", ""),
                    score=score,
                )
            )
        return results


def build_command() -> None:
    idx = InvertedIndex()
    idx.build()
    idx.save()


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    idx.load()
    seen: set[int] = set()
    results: list[dict] = []
    for token in tokenize_text(query):
        for doc_id in idx.get_documents(token):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc = idx.docmap.get(doc_id)
            if not doc:
                continue
            results.append(doc)
            if len(results) >= limit:
                return results
    return results


def tf_command(doc_id: int, term: str) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term)


def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(term)


def tfidf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    score = 0.0
    for token in term.split():
        score += idx.get_tfidf(doc_id, token)
    return score


def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_idf(term)


def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_tf(doc_id, term, k1, b)


def bm25_search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    idx.load()
    return idx.bm25_search(query, limit)
