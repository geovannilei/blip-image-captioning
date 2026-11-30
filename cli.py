"""Command-line interface: caption images and optionally ask questions about them.

The target can be an image file, a folder of images, or a webpage URL.
With no target, every image in the examples/ folder is processed.

Examples:
    python cli.py                                  # all images in examples/
    python cli.py photos/                          # all images in another folder
    python cli.py photo.jpg -q "What color is the car?" -q "Is it indoors?"
    python cli.py https://example.com/article      # images on a webpage
    python cli.py --markdown > results.md          # README-ready results table
"""

import argparse
import sys
from pathlib import Path
from urllib.parse import quote

import blip

EXAMPLES_DIR = Path(__file__).parent / "examples"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_QUESTION = "What is in the picture?"


def is_url(target):
    return target.lower().startswith(("http://", "https://"))


def local_items(target):
    """Return [(label, link, image_path, alt)] for a file or folder path."""
    path = Path(target)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    elif path.is_file():
        files = [path]
    else:
        raise SystemExit(f"Not found: {path}")

    root = Path.cwd()
    items = []
    for f in files:
        shown = f.resolve().relative_to(root) if f.resolve().is_relative_to(root) else f
        items.append((str(shown), quote(shown.as_posix()), f, None))
    return items


def web_items(url, max_images):
    """Return [(label, link, PIL image, alt)] for the images on a webpage."""
    import webpage  # only needed for URLs

    try:
        images, skipped = webpage.scrape_images(url, max_images=max_images)
    except Exception as exc:
        raise SystemExit(f"Could not read {url}: {exc}")
    for img_url, reason in skipped:
        print(f"skipped {img_url}: {reason}", file=sys.stderr)
    return [(img.url, img.url, img.image, img.alt) for img in images]


def print_markdown(results, questions, with_alt):
    """Print results as a Markdown table for the README."""
    headers = ["Image", *(["Alt text"] if with_alt else []), "Caption", *questions]
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for link, alt, caption, answers in results:
        cells = [f'<img src="{link}" width="200">']
        if with_alt:
            cells.append(alt or "_(none)_")
        cells += [caption, *answers]
        print("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")


def main():
    parser = argparse.ArgumentParser(description="BLIP image captioning and VQA")
    parser.add_argument(
        "target", nargs="?", default=str(EXAMPLES_DIR),
        help="image file, folder of images, or webpage URL (default: examples/)",
    )
    parser.add_argument(
        "-q", "--question", action="append", default=[],
        help=f'question to ask about each image (repeatable; default: "{DEFAULT_QUESTION}")',
    )
    parser.add_argument(
        "-p", "--prompt", default=None,
        help='optional caption prefix, e.g. "a photography of"',
    )
    parser.add_argument(
        "-n", "--max-images", type=int, default=10,
        help="maximum number of images to caption from a webpage (default: 10)",
    )
    parser.add_argument(
        "--markdown", action="store_true",
        help="print a Markdown table you can paste into the README",
    )
    args = parser.parse_args()

    from_web = is_url(args.target)
    items = web_items(args.target, args.max_images) if from_web else local_items(args.target)
    if not items:
        raise SystemExit(f"No usable images found in {args.target}")
    questions = args.question or [DEFAULT_QUESTION]

    results = []
    for label, link, image, alt in items:
        caption = blip.caption(image, prompt=args.prompt)
        answers = [blip.answer(image, q) for q in questions]
        results.append((link, alt, caption, answers))
        if not args.markdown:
            print(f"\n{label}")
            if from_web:
                print(f"  Alt text: {alt or '(none)'}")
            print(f"  Caption: {caption}")
            for q, a in zip(questions, answers):
                print(f"  Q: {q}\n  A: {a}")

    if args.markdown:
        print_markdown(results, questions, with_alt=from_web)


if __name__ == "__main__":
    main()
