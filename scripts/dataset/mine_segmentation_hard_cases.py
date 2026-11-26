#!/usr/bin/env python3
"""Mine hard segmentation cases and audit full-frame YOLO-seg labels."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.config import get_output_root, get_project_data_root
from src.data.hard_negative_mining import (
    audit_full_frame_labels,
    mine_inference_hard_cases,
    write_hard_case_candidates_csv_atomic,
)
from src.export.segmenter_export import write_json_atomic


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with centralized project paths."""
    project_data = get_project_data_root()
    output = get_output_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=project_data / "leaf_detection" / "detector_dataset",
    )
    parser.add_argument(
        "--inference-manifest",
        type=Path,
        default=(
            output / "full_dataset_inference" / "2026-08-27_updated_hf_dataset" / "manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output / "leaf_detection" / "phase1_hard_cases",
    )
    parser.add_argument("--full-frame-threshold", type=float, default=0.90)
    parser.add_argument("--top-k", type=int, default=100)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run full-frame label audit and inference hard-case mining, writing atomic artifacts."""
    args = build_parser().parse_args(argv)
    label_audit = audit_full_frame_labels(
        args.dataset_root,
        full_frame_threshold=args.full_frame_threshold,
    )

    inference_mining: dict[str, Any] | None = None
    all_candidates: list[dict[str, Any]] = []
    if args.inference_manifest is not None and args.inference_manifest.is_file():
        inference_mining = mine_inference_hard_cases(
            args.inference_manifest,
            top_k=args.top_k,
        )
        for category in (
            "near_full_frame_suspects",
            "high_confidence_rejected",
            "no_detection_failures",
        ):
            all_candidates.extend(inference_mining["candidates"].get(category, []))

    summary_payload: dict[str, Any] = {
        "dataset_root": str(args.dataset_root),
        "inference_manifest": str(args.inference_manifest) if args.inference_manifest else None,
        "inference_manifest_found": inference_mining is not None,
        "full_frame_threshold": args.full_frame_threshold,
        "top_k": args.top_k,
        "label_audit": label_audit,
        "inference_mining": inference_mining,
    }

    output_dir: Path = args.output_dir
    summary_path = output_dir / "phase1_hard_cases_summary.json"
    candidates_path = output_dir / "hard_case_candidates.csv"
    write_json_atomic(summary_path, summary_payload)
    write_hard_case_candidates_csv_atomic(candidates_path, all_candidates)

    totals = label_audit["totals"]
    print(f"Summary written: {summary_path}")
    print(f"Candidates CSV written: {candidates_path} ({len(all_candidates)} rows)")
    print(
        f"Labels audited: {totals['total_images']} "
        f"(background={totals['background_images']}, "
        f"full_frame={totals['full_frame_images']})"
    )


if __name__ == "__main__":
    main()
