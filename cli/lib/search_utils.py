import json
import os
import string
from functools import lru_cache
from typing import Any

DEFAULT_ALPHA = 0.5
RRF_K = 60
SEARCH_MULTIPLIER = 5

DEFAULT_SEARCH_LIMIT = 5
DOCUMENT_PREVIEW_LENGTH = 100
SCORE_PRECISION = 3

BM25_K1 = 1.5
BM25_B = 0.75
TITLE_BOOST = 2.0

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATA_PATH = os.path.join(DATA_DIR, "movies.json")
STOPWORDS_PATH = os.path.join(DATA_DIR, "stopwords.txt")
GOLDEN_DATASET_PATH = os.path.join(DATA_DIR, "golden_dataset.json")

CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")

DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 1
DEFAULT_SEMANTIC_CHUNK_SIZE = 4

MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
CHUNK_METADATA_PATH = os.path.join(CACHE_DIR, "chunk_metadata.json")


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.replace("`", "'")
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


@lru_cache(maxsize=1)
def load_stopwords() -> list[str]:
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
        raw = f.read().splitlines()
    processed = []
    for word in raw:
        cleaned = preprocess_text(word)
        if cleaned:
            processed.append(cleaned)
    return processed


def load_movies() -> list[dict]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "movies" in data:
        return data["movies"]
    return data


def load_golden_dataset() -> dict:
    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def format_search_result(
    doc_id: Any,
    title: str,
    document: str,
    score: float,
    **metadata: Any,
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "title": title,
        "document": document,
        "score": round(float(score), SCORE_PRECISION),
        "metadata": metadata if metadata else {},
    }
