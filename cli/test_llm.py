#!/usr/bin/env python3
"""Verify OpenRouter access via the OpenAI SDK."""

from dotenv import load_dotenv

from lib.llm import complete


def main() -> None:
    load_dotenv()
    answer = complete("Reply with a single short sentence confirming you can search movies.")
    print(answer)


if __name__ == "__main__":
    main()
