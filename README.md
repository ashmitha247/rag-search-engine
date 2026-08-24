# Hoopla — Search Engine & RAG Pipeline

A hands-on implementation of modern information retrieval techniques, built progressively from **lexical search to semantic, hybrid, and RAG-based retrieval**.

## Overview

Hoopla is a movie search engine (think the search bar on a streaming app). The point of the project was to see how search systems retrieve relevant information *before* an LLM generates an answer.

It progresses through:

**Preprocessing → TF-IDF → BM25 → Semantic Search → Chunking → Hybrid Search → Query Rewriting → Reranking → RAG → Agentic Retrieval → Multimodal Search**

Rather than treating RAG as just an LLM + vector database, the retrieval pieces underneath it are implemented locally and evaluated on their own.

## Features

* Text preprocessing (normalize, stopwords, stemming)
* TF-IDF and inverted indexes
* BM25 lexical retrieval
* Title-field ranking boosts
* Sentence-transformer embeddings and cosine similarity
* Local vector cache (`.npy` files, not a hosted vector DB)
* Document chunking for retrieval
* Hybrid lexical + semantic search (weighted scores and RRF)
* LLM query rewriting / spell correction / expansion via OpenRouter
* Retrieval reranking (LLM and a cross-encoder)
* Precision / recall / F1 evaluation
* Retrieval-Augmented Generation (answer, summarize, citations, Q&A)
* Agentic retrieval with tool calling
* CLIP image-to-text search
* CLIs for running search experiments
* Docker Compose services so each search component runs in the same reproducible image

## Architecture

```text
                         User Query
                             │
                             ▼
                    ┌─────────────────┐
                    │ Query Processing│
                    └────────┬────────┘
                             │
                 ┌───────────┴───────────┐
                 ▼                       ▼
          Keyword Search          Semantic Search
          TF-IDF / BM25             Embeddings
                 │                       │
                 └───────────┬───────────┘
                             ▼
                      Hybrid Retrieval
                             │
                             ▼
                         Reranking
                             │
                             ▼
                      Relevant Chunks
                             │
                             ▼
                            LLM
                             │
                             ▼
                      Generated Answer
```

Keyword and semantic search can also be called on their own. The agent CLI lets the model pick which retriever to use and retry if the first pass is weak.

## Search Approaches

| Approach        | Purpose                                     |
| --------------- | ------------------------------------------- |
| TF-IDF          | Baseline lexical retrieval                  |
| BM25            | Improved lexical ranking                    |
| Semantic Search | Retrieve by meaning rather than exact terms |
| Hybrid Search   | Combine lexical and semantic signals        |
| Reranking       | Re-score retrieved candidates               |
| RAG             | Generate answers using retrieved context    |
| Agentic         | Iteratively search with tool calls          |
| Multimodal      | Search movies from an image (CLIP)          |

## Project Structure

```text
rag-search-engine/
│
├── cli/                         # Command-line entry points
│   ├── keyword_search_cli.py
│   ├── semantic_search_cli.py
│   ├── hybrid_search_cli.py
│   ├── evaluation_cli.py
│   ├── augmented_generation_cli.py
│   ├── agentic_search_cli.py
│   ├── multimodal_search_cli.py
│   ├── describe_image_cli.py
│   └── lib/                     # Retrieval implementations
│       ├── search_utils.py
│       ├── keyword_search.py
│       ├── semantic_search.py
│       ├── hybrid_search.py
│       ├── query_enhancement.py
│       ├── reranking.py
│       ├── evaluation.py
│       ├── augmented_generation.py
│       ├── agentic.py
│       ├── multimodal_search.py
│       └── llm.py
│
├── data/                        # movies.json, stopwords, eval set (gitignored)
├── cache/                       # inverted index + embedding files (gitignored)
│
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## CLI

Each search stage has its own script. Commands take a subcommand, then the query.

```bash
# build the inverted index once
uv run cli/keyword_search_cli.py build

uv run cli/keyword_search_cli.py search "alien"
uv run cli/keyword_search_cli.py bm25search "Bear DiCaprio" --limit 5

uv run cli/semantic_search_cli.py search "gods among mortals"
uv run cli/semantic_search_cli.py search_chunked "gods among mortals"

uv run cli/hybrid_search_cli.py weighted-search "space western" --alpha 0.5
uv run cli/hybrid_search_cli.py rrf-search "scary bear movie" --enhance rewrite --rerank-method batch

uv run cli/evaluation_cli.py --limit 5
uv run cli/augmented_generation_cli.py rag "movies about time travel"
uv run cli/agentic_search_cli.py "that movie where a bear attacks Leonardo DiCaprio"
uv run cli/multimodal_search_cli.py image_search path/to/image.jpg
```

`--alpha 1` is all BM25, `0` is all semantic.

## Setup

### Requirements

* Python 3.13
* [uv](https://docs.astral.sh/uv/)
* Docker (optional, for the Compose setup below)

### Install

```bash
git clone https://github.com/ashmitha247/rag-search-engine.git
cd rag-search-engine

uv sync
```

Put `data/movies.json` and `data/stopwords.txt` in place if they are not already there (`data/` is gitignored). Copy `.env.example` to `.env` and add an OpenRouter key if you want query rewriting, RAG, or the agent.

```bash
cp .env.example .env
```

Lexical search does not need a key. First semantic/CLIP run downloads models from Hugging Face and writes them under `cache/`.

### Run

```bash
uv run cli/keyword_search_cli.py build
uv run cli/keyword_search_cli.py bm25search "your search query"
```

### Docker

Search components share one image and mount `data/` + `cache/` so indexes survive container restarts. Each Compose service is a separate entrypoint (keyword, semantic, hybrid, RAG, eval, agent, multimodal).

```bash
docker compose build

docker compose run --rm keyword-search build
docker compose run --rm keyword-search bm25search "alien" --limit 5
docker compose run --rm semantic-search search "gods among mortals"
docker compose run --rm hybrid-search rrf-search "scary bear movie"
docker compose run --rm rag rag "movies about time travel"
```

Hugging Face model downloads persist in the `hf-cache` volume.

## Tech Stack

**Languages & Libraries**

* Python 3.13

**Retrieval**

* TF-IDF
* BM25
* Embeddings + cosine similarity
* Local vector cache
* Hybrid retrieval (weighted / RRF)
* Reranking

**LLM / RAG**

* OpenRouter (`openrouter/free`)
* OpenAI-compatible SDK
* Retrieval-Augmented Generation
* Tool-calling agent

**Development**

* uv
* Docker / Docker Compose
* Argparse

