#!/usr/bin/env python3

import argparse

from lib.agentic import agent_search_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic movie search CLI")
    parser.add_argument("query", type=str, help="Natural-language search request")
    args = parser.parse_args()

    result = agent_search_command(args.query)
    if result["tool_trace"]:
        print("Tool calls:")
        for step in result["tool_trace"]:
            print(f" - {step['tool']}: {step['arguments']}")
        print()
    print("Agent answer:")
    print(result["answer"])


if __name__ == "__main__":
    main()
