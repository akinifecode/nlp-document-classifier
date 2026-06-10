"""Command-line interface.

Usage::

    python -m app.cli train                 # train + print per-class report
    python -m app.cli evaluate              # evaluate the persisted model
    python -m app.cli process --file doc.txt
    python -m app.cli process --text "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import get_settings
from .service import DocumentService


def _print_report(title: str, metrics: dict) -> None:
    print(f"\n{title}  (accuracy={metrics['accuracy']}, macro_f1={metrics['macro_f1']})")
    print(f"{'class':<20}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    print("-" * 56)
    for label, stats in metrics["per_class"].items():
        print(f"{label:<20}{stats['precision']:>10}{stats['recall']:>9}"
              f"{stats['f1']:>8}{stats['support']:>9}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP document classifier CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    sub.add_parser("evaluate")
    proc = sub.add_parser("process")
    proc.add_argument("--text", type=str)
    proc.add_argument("--file", type=str)
    args = parser.parse_args()

    service = DocumentService(get_settings())

    if args.command == "train":
        _print_report("Test metrics", service.train())
    elif args.command == "evaluate":
        _print_report("Evaluation metrics", service.evaluate())
    elif args.command == "process":
        text = Path(args.file).read_text() if args.file else (args.text or "")
        if not text.strip():
            parser.error("provide --text or --file")
        result = service.process(text)
        print(f"\ndoc_type: {result.classification.doc_type} "
              f"(confidence={result.classification.confidence})")
        print("entities:")
        for e in result.entities:
            tag = " [masked]" if e.masked else ""
            print(f"  {e.type:<16} {e.value}{tag}")
        print("\ngrouped:", json.dumps(service.extractor.extract_grouped(text), indent=2))


if __name__ == "__main__":
    main()
