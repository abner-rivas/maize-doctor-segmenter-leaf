#!/usr/bin/env python3
"""Prepare negative/background images with empty YOLO-seg labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import get_project_data_root
from src.data.negative_samples import prepare_negative_samples


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for negative sample preparation."""
    leaf_root = get_project_data_root() / "leaf_detection"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=leaf_root / "negative_samples",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=leaf_root / "detector_dataset",
    )
    return parser


def main() -> None:
    """Run negative sample preparation and print JSON summary."""
    args = build_parser().parse_args()
    summary = prepare_negative_samples(
        args.source_dir,
        args.output_dir,
        dataset_root=args.dataset_root,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
