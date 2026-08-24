import argparse
import base64
import mimetypes

from dotenv import load_dotenv

from lib.llm import chat


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Rewrite a query using an image and OpenRouter")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--query", type=str, required=True, help="Text query to rewrite")
    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    with open(args.image, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    system_prompt = (
        "Given the included image and text query, rewrite the text query to improve "
        "search results from a movie database. Synthesize visual and textual information, "
        "focus on movie-specific details (actors, scenes, style), and return only the "
        "rewritten query with no extra commentary."
    )
    response = chat(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": args.query.strip()},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    },
                ],
            },
        ]
    )
    print(f"Rewritten query: {(response.choices[0].message.content or '').strip()}")


if __name__ == "__main__":
    main()
