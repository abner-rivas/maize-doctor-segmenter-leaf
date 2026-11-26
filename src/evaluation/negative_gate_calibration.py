"""Quality-gate calibration with negative (non-leaf) control samples."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.evaluation.segmentation_gate_calibration import (
    GOOD_LABEL,
    NON_GOOD_LABELS,
    GateCalibrationError,
    calibrated_status,
    evaluate_gate,
)
from src.segmentation.quality import SegmentationQualityGateConfig

__all__ = [
    "DEFAULT_MAX_NEGATIVE_FPR",
    "NEGATIVE_LABEL",
    "GateCalibrationError",
    "calibrate_gate_with_negatives",
    "calibrated_status",
    "calibrated_status_with_foliage",
    "evaluate_gate",
    "evaluate_gate_with_negatives",
]

NEGATIVE_LABEL = "NEGATIVE"
DEFAULT_MAX_NEGATIVE_FPR = 0.02


def _parse_foliage_ratio(row: Mapping[str, str]) -> float | None:
    raw = row.get("foliage_pixel_ratio", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise GateCalibrationError(
            f"foliage_pixel_ratio no es numérico en {row.get('image_id', '?')}"
        ) from exc
    if not math.isfinite(value):
        raise GateCalibrationError(
            f"foliage_pixel_ratio no es finito en {row.get('image_id', '?')}"
        )
    return value


def _result_float(result: Mapping[str, object], key: str) -> float:
    value = result[key]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise GateCalibrationError(f"Resultado no numérico: {key}")
    return float(value)


def calibrated_status_with_foliage(
    row: Mapping[str, str],
    gate: SegmentationQualityGateConfig,
    *,
    min_foliage_ratio: float = 0.15,
    reject_multiple_eligible: bool = False,
) -> str:
    """Replay quality-gate rules plus an optional foliage-pixel-ratio check."""
    if not math.isfinite(min_foliage_ratio) or not 0.0 <= min_foliage_ratio <= 1.0:
        raise ValueError("min_foliage_ratio debe estar entre 0 y 1")
    base_status = calibrated_status(
        row,
        gate,
        reject_multiple_eligible=reject_multiple_eligible,
    )
    if base_status == "reliable":
        foliage_ratio = _parse_foliage_ratio(row)
        if foliage_ratio is not None and foliage_ratio < min_foliage_ratio:
            return "uncertain"
    return base_status


def evaluate_gate_with_negatives(
    positive_rows: Sequence[Mapping[str, str]],
    negative_rows: Sequence[Mapping[str, str]],
    gate: SegmentationQualityGateConfig,
    *,
    min_foliage_ratio: float = 0.15,
    reject_multiple_eligible: bool = False,
    max_negative_fpr: float = DEFAULT_MAX_NEGATIVE_FPR,
) -> dict[str, object]:
    """Evaluate a quality gate across positive leaf rows and negative non-leaf rows."""
    if not math.isfinite(max_negative_fpr) or not 0.0 <= max_negative_fpr <= 1.0:
        raise ValueError("max_negative_fpr debe estar entre 0 y 1")

    positive_statuses = [
        calibrated_status_with_foliage(
            row,
            gate,
            min_foliage_ratio=min_foliage_ratio,
            reject_multiple_eligible=reject_multiple_eligible,
        )
        for row in positive_rows
    ]
    positive_reliable = [
        row
        for row, status in zip(positive_rows, positive_statuses, strict=True)
        if status == "reliable"
    ]
    positive_total = len(positive_rows)
    good_total = sum(row.get("quality_label") == GOOD_LABEL for row in positive_rows)
    reliable_good = sum(row.get("quality_label") == GOOD_LABEL for row in positive_reliable)
    positive_false_reliable = sum(
        row.get("quality_label") in NON_GOOD_LABELS for row in positive_reliable
    )
    good_mask_coverage = reliable_good / good_total if good_total > 0 else 0.0
    positive_reliability_precision = (
        reliable_good / len(positive_reliable) if positive_reliable else 0.0
    )

    negative_statuses = [
        calibrated_status_with_foliage(
            row,
            gate,
            min_foliage_ratio=min_foliage_ratio,
            reject_multiple_eligible=reject_multiple_eligible,
        )
        for row in negative_rows
    ]
    negative_false_reliable_rows = [
        row
        for row, status in zip(negative_rows, negative_statuses, strict=True)
        if status == "reliable"
    ]
    negative_total = len(negative_rows)
    negative_false_reliable = len(negative_false_reliable_rows)
    negative_rejected = sum(status in {"uncertain", "failed"} for status in negative_statuses)
    negative_fpr = negative_false_reliable / negative_total if negative_total > 0 else 0.0

    combined_false_reliable = positive_false_reliable + negative_false_reliable
    total_reliable = len(positive_reliable) + negative_false_reliable
    combined_reliability_precision = reliable_good / total_reliable if total_reliable > 0 else 0.0

    return {
        **gate.to_metadata(),
        "positive_total": positive_total,
        "good_total": good_total,
        "reliable_good": reliable_good,
        "positive_false_reliable": positive_false_reliable,
        "good_mask_coverage": good_mask_coverage,
        "positive_reliability_precision": positive_reliability_precision,
        "negative_total": negative_total,
        "negative_false_reliable": negative_false_reliable,
        "negative_rejected": negative_rejected,
        "negative_fpr": negative_fpr,
        "combined_false_reliable": combined_false_reliable,
        "combined_reliability_precision": combined_reliability_precision,
        "min_foliage_ratio": float(min_foliage_ratio),
        "max_negative_fpr": float(max_negative_fpr),
        "passes_fpr_target": negative_fpr <= max_negative_fpr,
        "negative_false_reliable_ids": [
            row.get("image_id", "") for row in negative_false_reliable_rows
        ],
    }


def calibrate_gate_with_negatives(
    positive_rows: Sequence[Mapping[str, str]],
    negative_rows: Sequence[Mapping[str, str]],
    *,
    baseline: SegmentationQualityGateConfig | None = None,
    foliage_thresholds: Sequence[float] = (0.0, 0.10, 0.15, 0.20, 0.25),
    max_negative_fpr: float = DEFAULT_MAX_NEGATIVE_FPR,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Sweep foliage thresholds on the baseline gate to bound negative FPR."""
    if not foliage_thresholds:
        raise GateCalibrationError("foliage_thresholds no puede estar vacío")
    gate = baseline if baseline is not None else SegmentationQualityGateConfig()
    results = [
        evaluate_gate_with_negatives(
            positive_rows,
            negative_rows,
            gate,
            min_foliage_ratio=threshold,
            max_negative_fpr=max_negative_fpr,
        )
        for threshold in foliage_thresholds
    ]

    def rank(result: Mapping[str, object]) -> tuple[bool, float, float, float]:
        passes = bool(result["passes_fpr_target"])
        coverage = _result_float(result, "good_mask_coverage")
        combined_fp = _result_float(result, "combined_false_reliable")
        threshold = _result_float(result, "min_foliage_ratio")
        return (
            passes,
            coverage,
            -combined_fp,
            -abs(threshold - 0.15),
        )

    ordered = sorted(results, key=rank, reverse=True)
    recommended = ordered[0]
    return recommended, ordered
