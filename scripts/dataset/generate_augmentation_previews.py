#!/usr/bin/env python3
"""Generate visual augmentation preview grids for YOLO-seg training samples."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import get_output_root, get_project_data_root
from src.data.augmentation_preview import generate_dataset_augmentation_previews


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for augmentation preview generation."""
    project_data = get_project_data_root()
    outputs = get_output_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=project_data / "leaf_detection" / "detector_dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=outputs / "leaf_detection" / "augmentation_previews",
    )
    parser.add_argument("--sample-count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run dataset augmentation preview generation from CLI arguments."""
    args = build_parser().parse_args(argv)
    manifest = generate_dataset_augmentation_previews(
        args.dataset_root,
        args.output_dir,
        sample_count=args.sample_count,
        seed=args.seed,
    )
    print(f"Samples generated: {manifest['samples_generated']}")
    print(f"Output dir: {manifest['output_dir']}")


if __name__ == "__main__":
    main()
