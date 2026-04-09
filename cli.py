"""
DocuParse CLI
Usage:
  python -m docuparse.cli --image passport.jpg
  python -m docuparse.cli --image id_card.png --strategy trocr --out result.json
"""

import argparse
import json
import sys
from pathlib import Path

from .extractor import DocuParsepipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docuparse",
        description="Extract structured fields from passport / ID images.",
    )
    p.add_argument("--image",    required=True,   help="Path to the document image.")
    p.add_argument("--strategy", default="ensemble",
                   choices=["donut", "trocr", "ensemble"],
                   help="Extraction strategy (default: ensemble).")
    p.add_argument("--donut-model",  default=None, help="Override Donut HF model ID.")
    p.add_argument("--trocr-model",  default=None, help="Override TrOCR HF model ID.")
    p.add_argument("--device",       default=None, help="Force device: 'cpu' or 'cuda'.")
    p.add_argument("--out",          default=None, help="Write JSON output to this file.")
    p.add_argument("--pretty",       action="store_true", help="Pretty-print JSON.")
    return p


def main():
    args = build_parser().parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    pipeline = DocuParsepipeline(
        donut_model=args.donut_model,
        trocr_model=args.trocr_model,
        device=args.device,
        strategy=args.strategy,
    )

    doc = pipeline.run(image_path)
    output = json.dumps(doc.to_dict(), indent=2 if args.pretty else None, ensure_ascii=False)

    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"Results saved → {args.out}")
    else:
        print(output)


if __name__ == "__main__":
    main()