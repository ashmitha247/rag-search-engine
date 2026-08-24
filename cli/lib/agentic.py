import json

from .hybrid_search import HybridSearch
from .keyword_search import InvertedIndex
from .llm import chat
from .search_utils import DEFAULT_SEARCH_LIMIT, RRF_K, load_movies
from .semantic_search import ChunkedSemanticSearch

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "keyword_search",
            "description": "Lexical BM25 keyword search over movie titles and descriptions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword query"},
                    "limit": {"type": "integer", "description": "Max results", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": "Semantic search over movie descriptions using embeddings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language query"},
                    "limit": {"type": "integer", "description": "Max results", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hybrid_search",
            "description": "Hybrid BM25 + semantic search using reciprocal rank fusion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Max results", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
]


class SearchAgent:
    def __init__(self, documents: list[dict] | None = None) -> None:
        self.documents = documents or load_movies()
        self.idx = InvertedIndex()
        if not self.idx.docmap:
            try:
                self.idx.load()
            except FileNotFoundError:
                self.idx.build()
                self.idx.save()
        self.semantic = ChunkedSemanticSearch()
        self.semantic.load_or_create_chunk_embeddings(self.documents)
        self.hybrid = HybridSearch(self.documents)

    def _serialize(self, results: list[dict]) -> str:
        compact = [
            {
                "id": r.get("id"),
                "title": r.get("title"),
                "score": r.get("score"),
                "document": (r.get("document") or r.get("description") or "")[:240],
            }
            for r in results
        ]
        return json.dumps(compact)

    def _call_tool(self, name: str, arguments: dict) -> str:
        query = arguments.get("query", "")
        limit = int(arguments.get("limit", DEFAULT_SEARCH_LIMIT))
        if name == "keyword_search":
            return self._serialize(self.idx.bm25_search(query, limit))
        if name == "semantic_search":
            return self._serialize(self.semantic.search_chunks(query, limit))
        if name == "hybrid_search":
            return self._serialize(self.hybrid.rrf_search(query, k=RRF_K, limit=limit))
        return json.dumps({"error": f"Unknown tool: {name}"})

    def run(self, user_query: str, max_steps: int = 6) -> dict:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a movie search agent for Hoopla. Use the search tools to find "
                    "relevant movies. You may refine the query and call tools more than once. "
                    "When you have enough evidence, answer the user with movie titles and a "
                    "brief explanation."
                ),
            },
            {"role": "user", "content": user_query},
        ]
        tool_trace = []

        for _ in range(max_steps):
            response = chat(messages, tools=TOOLS, tool_choice="auto")
            message = response.choices[0].message
            tool_calls = message.tool_calls or []
            if not tool_calls:
                return {
                    "query": user_query,
                    "answer": (message.content or "").strip(),
                    "tool_trace": tool_trace,
                }

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in tool_calls
                    ],
                }
            )

            for call in tool_calls:
                args = json.loads(call.function.arguments or "{}")
                result = self._call_tool(call.function.name, args)
                tool_trace.append({"tool": call.function.name, "arguments": args})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result,
                    }
                )

        return {
            "query": user_query,
            "answer": "Stopped after the maximum number of tool-calling steps.",
            "tool_trace": tool_trace,
        }


def agent_search_command(query: str) -> dict:
    agent = SearchAgent()
    return agent.run(query)
