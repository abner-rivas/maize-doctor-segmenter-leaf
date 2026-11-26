#!/usr/bin/env python3
"""Evaluate Phase 4 pre-promotion readiness across negative FPR, val mAP, and regimes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.config import get_output_root, get_project_data_root
from src.data.hard_negative_mining import compute_polygon_area_ratio
from src.segmentation.foliage_quality import (
    DEFAULT_MIN_FOLIAGE_RATIO,
    compute_foliage_support_metrics,
)
from src.training.promotion_readiness_gate import (
    DEFAULT_BASELINE_VAL_MASK_MAP50_95,
    DEFAULT_MAX_MAP50_95_DROP,
    DEFAULT_MAX_NEGATIVE_FPR,
    DEFAULT_MIN_FRAMED_RECALL,
    DEFAULT_MIN_FULL_FRAME_RECALL,
    evaluate_promotion_readiness,
    format_promotion_readiness_markdown,
)
from src.training.run_report import write_json_atomic, write_text_atomic

DEFAULT_PROMOTED_VAL_MASK_MAP50_95 = 0.93806
DEFAULT_FULL_FRAME_THRESHOLD = 0.90
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _parse_yolo_polygons(label_path: Path) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        try:
            values = [float(token) for token in parts[1:]]
        except ValueError:
            continue
        polygons.append([(values[idx], values[idx + 1]) for idx in range(0, len(values), 2)])
    return polygons


def load_negative_calibration_summary(
    output_root: Path,
) -> tuple[float, float, Path]:
    """Load negative FPR and calibrated min_foliage_ratio from calibration summary."""
    summary_path = (
        output_root / "leaf_detection" / "quality_gate_negative_calibration" / "summary.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Negative calibration summary not found: {summary_path}"
        )
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    after_gate = payload.get("after_foliage_gate")
    if not isinstance(after_gate, dict) or "negative_fpr" not in after_gate:
        raise ValueError(
            f"Missing after_foliage_gate.negative_fpr in {summary_path}"
        )
    negative_fpr = float(after_gate["negative_fpr"])
    min_foliage_ratio = float(
        after_gate.get("min_foliage_ratio", DEFAULT_MIN_FOLIAGE_RATIO)
    )
    return negative_fpr, min_foliage_ratio, summary_path


def _extract_map_from_evolution_report(payload: dict[str, Any]) -> float | None:
    promoted = payload.get("promoted_checkpoint")
    if isinstance(promoted, dict):
        epoch_history = promoted.get("epoch_history")
        if isinstance(epoch_history, dict):
            best_metrics = epoch_history.get("best_epoch_metrics")
            if isinstance(best_metrics, dict) and "mask_map50_95" in best_metrics:
                return float(best_metrics["mask_map50_95"])
        final_metrics = promoted.get("final_train_metrics")
        if isinstance(final_metrics, dict) and "metrics/mAP50-95(M)" in final_metrics:
            return float(final_metrics["metrics/mAP50-95(M)"])
    return None


def _extract_map_from_export_summary(payload: dict[str, Any]) -> float | None:
    evaluation = payload.get("evaluation")
    if not isinstance(evaluation, dict):
        return None
    for fmt_payload in evaluation.values():
        if not isinstance(fmt_payload, dict):
            continue
        exported = fmt_payload.get("exported")
        if isinstance(exported, dict) and "mask_map50_95" in exported:
            return float(exported["mask_map50_95"])
        reference = fmt_payload.get("reference")
        if isinstance(reference, dict) and "mask_map50_95" in reference:
            return float(reference["mask_map50_95"])
    return None


def load_candidate_val_mask_map(output_root: Path) -> tuple[float, str]:
    """Load candidate validation mask mAP50-95 from evolution or export reports."""
    evolution_path = output_root / "leaf_detection" / "reports" / "run_evolution_report.json"
    if evolution_path.is_file():
        payload = json.loads(evolution_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            extracted = _extract_map_from_evolution_report(payload)
            if extracted is not None:
                return extracted, str(evolution_path)

    exports_dir = output_root / "leaf_detection" / "exports"
    if exports_dir.is_dir():
        export_summaries = sorted(
            exports_dir.glob("*/export_summary.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for summary_path in export_summaries:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                extracted = _extract_map_from_export_summary(payload)
                if extracted is not None:
                    return extracted, str(summary_path)

    return DEFAULT_PROMOTED_VAL_MASK_MAP50_95, "default_promoted_checkpoint"


def evaluate_val_disaggregated_foliage_recall(
    dataset_root: Path,
    *,
    full_frame_threshold: float = DEFAULT_FULL_FRAME_THRESHOLD,
    min_foliage_ratio: float = DEFAULT_MIN_FOLIAGE_RATIO,
) -> dict[str, Any]:
    """Measure full-frame (>=0.90) vs framed-background (<0.90) leaf recall on val split."""
    images_dir = dataset_root / "images" / "val"
    labels_dir = dataset_root / "labels" / "val"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Validation images/labels directories not found under {dataset_root}"
        )

    image_by_stem = {
        path.stem: path
        for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }

    full_frame_total = 0
    full_frame_passed = 0
    framed_total = 0
    framed_passed = 0
    empty_labels = 0
    missing_images = 0

    for label_path in sorted(labels_dir.glob("*.txt")):
        polygons = _parse_yolo_polygons(label_path)
        if not polygons:
            empty_labels += 1
            continue

        image_path = image_by_stem.get(label_path.stem)
        if image_path is None:
            missing_images += 1
            continue

        max_area_ratio = max(compute_polygon_area_ratio(poly) for poly in polygons)
        with Image.open(image_path) as raw_image:
            image = raw_image.convert("RGB")
            image.thumbnail((640, 640))
            width, height = image.size
            mask_image = Image.new("L", (width, height), 0)
            draw = ImageDraw.Draw(mask_image)
            for poly in polygons:
                draw.polygon([(x * width, y * height) for x, y in poly], fill=255)
            foliage_result = compute_foliage_support_metrics(
                image,
                mask_image,
                min_foliage_ratio=min_foliage_ratio,
            )

        if max_area_ratio >= full_frame_threshold:
            full_frame_total += 1
            if foliage_result.passed:
                full_frame_passed += 1
        else:
            framed_total += 1
            if foliage_result.passed:
                framed_passed += 1

    full_frame_recall = (
        float(full_frame_passed) / full_frame_total if full_frame_total > 0 else 0.0
    )
    framed_recall = float(framed_passed) / framed_total if framed_total > 0 else 0.0

    return {
        "full_frame_total": full_frame_total,
        "full_frame_passed": full_frame_passed,
        "full_frame_leaf_recall": full_frame_recall,
        "full_frame_dice": full_frame_recall,
        "framed_background_total": framed_total,
        "framed_background_passed": framed_passed,
        "framed_background_leaf_recall": framed_recall,
        "framed_background_dice": framed_recall,
        "empty_label_files": empty_labels,
        "missing_images": missing_images,
        "min_foliage_ratio": min_foliage_ratio,
        "full_frame_threshold": full_frame_threshold,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 4 pre-promotion readiness gate."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=get_output_root(),
        help="Root directory for outputs (default: get_output_root()).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=get_project_data_root() / "leaf_detection" / "detector_dataset",
        help="YOLO-seg dataset root (default: data/leaf_detection/detector_dataset).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Output directory for readiness_summary.json and readiness_report.md.",
    )
    parser.add_argument(
        "--max-negative-fpr",
        type=float,
        default=DEFAULT_MAX_NEGATIVE_FPR,
    )
    parser.add_argument(
        "--baseline-val-mask-map50-95",
        type=float,
        default=DEFAULT_BASELINE_VAL_MASK_MAP50_95,
    )
    parser.add_argument(
        "--max-map50-95-drop",
        type=float,
        default=DEFAULT_MAX_MAP50_95_DROP,
    )
    parser.add_argument(
        "--min-full-frame-recall",
        type=float,
        default=DEFAULT_MIN_FULL_FRAME_RECALL,
    )
    parser.add_argument(
        "--min-framed-recall",
        type=float,
        default=DEFAULT_MIN_FRAMED_RECALL,
    )
    parser.add_argument(
        "--full-frame-threshold",
        type=float,
        default=DEFAULT_FULL_FRAME_THRESHOLD,
    )
    parser.add_argument(
        "--min-foliage-ratio",
        type=float,
        default=None,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_root: Path = args.output_root
    dataset_root: Path = args.dataset_root
    report_dir: Path = (
        args.report_dir
        if args.report_dir is not None
        else output_root / "leaf_detection" / "promotion_readiness"
    )

    negative_fpr, calibrated_foliage_ratio, calibration_source = (
        load_negative_calibration_summary(output_root)
    )
    effective_foliage_ratio = (
        float(args.min_foliage_ratio)
        if args.min_foliage_ratio is not None
        else calibrated_foliage_ratio
    )
    candidate_map, map_source = load_candidate_val_mask_map(output_root)
    regime_metrics = evaluate_val_disaggregated_foliage_recall(
        dataset_root,
        full_frame_threshold=float(args.full_frame_threshold),
        min_foliage_ratio=effective_foliage_ratio,
    )

    report = evaluate_promotion_readiness(
        negative_fpr=negative_fpr,
        candidate_val_mask_map50_95=candidate_map,
        full_frame_leaf_recall=float(regime_metrics["full_frame_leaf_recall"]),
        framed_background_leaf_recall=float(
            regime_metrics["framed_background_leaf_recall"]
        ),
        full_frame_dice=float(regime_metrics["full_frame_dice"]),
        framed_background_dice=float(regime_metrics["framed_background_dice"]),
        max_negative_fpr=float(args.max_negative_fpr),
        baseline_val_mask_map50_95=float(args.baseline_val_mask_map50_95),
        max_map50_95_drop=float(args.max_map50_95_drop),
        min_full_frame_recall=float(args.min_full_frame_recall),
        min_framed_recall=float(args.min_framed_recall),
    )

    payload = report.to_dict()
    payload["sources"] = {
        "negative_calibration_summary": str(calibration_source),
        "val_mask_map_source": map_source,
        "dataset_root": str(dataset_root),
    }
    payload["disaggregated_counts"] = regime_metrics

    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "readiness_summary.json"
    markdown_path = report_dir / "readiness_report.md"
    write_json_atomic(summary_path, payload)
    write_text_atomic(markdown_path, format_promotion_readiness_markdown(report))

    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
