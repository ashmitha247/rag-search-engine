import argparse

from lib.multimodal_search import image_search_command, verify_image_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser(
        "verify_image_embedding", help="Verify image embedding generation"
    )
    verify_parser.add_argument("image", type=str, help="Path to image file")

    image_search_parser = subparsers.add_parser("image_search", help="Search for movies using image")
    image_search_parser.add_argument("image", type=str, help="Path to image file")
    image_search_parser.add_argument("--limit", type=int, default=5, help="Number of results")

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.image)
        case "image_search":
            result = image_search_command(args.image, args.limit)
            print(f"Image search results for: {result['image_path']}")
            print("=" * 60)
            for i, res in enumerate(result["results"], 1):
                print(f"{i}. {res['title']} (similarity: {res['score']:.3f})")
                print(f"   {res['document'][:100]}...")
                print()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
