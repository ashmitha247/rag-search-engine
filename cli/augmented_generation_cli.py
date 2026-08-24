import argparse

from lib.augmented_generation import (
    question_answer_command,
    rag_command,
    summarize_command,
    summarize_with_citations_command,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser("summarize", help="Summarize search results")
    summarize_parser.add_argument("query", type=str, help="Search query for summarization")
    summarize_parser.add_argument("--limit", type=int, default=5, help="Number of results to use")

    citations_parser = subparsers.add_parser("citations", help="Summarize with citations")
    citations_parser.add_argument("query", type=str, help="Search query")
    citations_parser.add_argument("--limit", type=int, default=5, help="Number of results to use")

    question_parser = subparsers.add_parser("question", help="Answer a question about movies")
    question_parser.add_argument("question", type=str, help="Question to answer")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of results to use")

    args = parser.parse_args()

    match args.command:
        case "rag":
            result = rag_command(args.query)
            print("Search Results:")
            for document in result.get("search_results", []):
                print(f" - {document['title']}")
            print()
            print("RAG Response:")
            print(result.get("answer") or result.get("error"))
        case "summarize":
            result = summarize_command(args.query, args.limit)
            print("Search Results:")
            for document in result.get("search_results", []):
                print(f" - {document['title']}")
            print()
            print("LLM Summary:")
            print(result.get("summary") or result.get("error"))
        case "citations":
            result = summarize_with_citations_command(args.query, args.limit)
            print("Search Results:")
            for document in result.get("search_results", []):
                print(f" - {document['title']}")
            print()
            print("LLM Answer:")
            print(result.get("summary") or result.get("error"))
        case "question":
            result = question_answer_command(args.question, args.limit)
            print("Search Results:")
            for document in result.get("search_results", []):
                print(f" - {document['title']}")
            print()
            print("Answer:")
            print(result.get("answer") or result.get("error"))
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
