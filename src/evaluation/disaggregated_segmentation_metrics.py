"""Métricas desagregadas de segmentación: hojas full-frame vs fondo complejo.

Permite verificar que rechazar objetos grandes no-hoja (carros, manos, asfalto,
cielo) no degrade la conservación de tejido en hojas que ocupan prácticamente
toda la imagen (``truth_area_fraction >= 0.90``), ni en escenas con fondo
complejo o múltiples hojas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any, Mapping, Sequence

DEFAULT_FULL_FRAME_AREA_THRESHOLD = 0.90


@dataclass(frozen=True)
class RegimeSummary:
    """Resumen agregado de métricas de segmentación para un régimen."""

    regime: str
    image_count: int
    detected_count: int
    detection_rate: float
    mean_iou: float
    mean_dice: float
    mean_leaf_pixel_recall: float
    mean_leaf_pixel_precision: float
    mean_under_segmentation_ratio: float
    mean_over_segmentation_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Convert the summary into a JSON-serializable dictionary."""
        return asdict(self)


def _parse_bool(value: object) -> bool:
    """Parse boolean or serialized boolean values safely."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "t", "yes", "y"}:
            return True
        if normalized in {"0", "false", "f", "no", "n", ""}:
            return False
    raise ValueError(f"Valor booleano inválido para 'detected': {value!r}")


def _parse_float(value: object, field_name: str) -> float:
    """Convert numeric or string metric values to float."""
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value.strip())
    raise ValueError(f"Valor numérico inválido para '{field_name}': {value!r}")


def _parse_int(value: object, field_name: str) -> int:
    """Convert numeric or string integer values to int."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(float(value.strip()))
    raise ValueError(f"Valor entero inválido para '{field_name}': {value!r}")


def summarize_regime(
    regime: str,
    rows: Sequence[Mapping[str, Any]],
) -> RegimeSummary:
    """Compute mean downstream segmentation metrics for a subset of rows."""
    if not rows:
        return RegimeSummary(
            regime=regime,
            image_count=0,
            detected_count=0,
            detection_rate=0.0,
            mean_iou=0.0,
            mean_dice=0.0,
            mean_leaf_pixel_recall=0.0,
            mean_leaf_pixel_precision=0.0,
            mean_under_segmentation_ratio=0.0,
            mean_over_segmentation_ratio=0.0,
        )

    image_count = len(rows)
    detected_count = sum(1 for row in rows if _parse_bool(row["detected"]))
    return RegimeSummary(
        regime=regime,
        image_count=image_count,
        detected_count=detected_count,
        detection_rate=detected_count / image_count,
        mean_iou=mean(_parse_float(row["iou"], "iou") for row in rows),
        mean_dice=mean(_parse_float(row["dice"], "dice") for row in rows),
        mean_leaf_pixel_recall=mean(
            _parse_float(row["leaf_pixel_recall"], "leaf_pixel_recall") for row in rows
        ),
        mean_leaf_pixel_precision=mean(
            _parse_float(row["leaf_pixel_precision"], "leaf_pixel_precision")
            for row in rows
        ),
        mean_under_segmentation_ratio=mean(
            _parse_float(row["under_segmentation_ratio"], "under_segmentation_ratio")
            for row in rows
        ),
        mean_over_segmentation_ratio=mean(
            _parse_float(row["over_segmentation_ratio"], "over_segmentation_ratio")
            for row in rows
        ),
    )


def disaggregate_segmentation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    full_frame_threshold: float = DEFAULT_FULL_FRAME_AREA_THRESHOLD,
    min_full_frame_recall: float = 0.90,
    min_framed_recall: float = 0.85,
) -> dict[str, Any]:
    """Disaggregate per-image segmentation metrics into full-frame and framed regimes."""
    if not (0.0 < full_frame_threshold <= 1.0):
        raise ValueError(
            "full_frame_threshold debe estar en el intervalo (0.0, 1.0], "
            f"recibido: {full_frame_threshold}"
        )

    full_frame_rows = [
        row
        for row in rows
        if _parse_float(row["truth_area_fraction"], "truth_area_fraction")
        >= full_frame_threshold
    ]
    framed_rows = [
        row
        for row in rows
        if _parse_float(row["truth_area_fraction"], "truth_area_fraction")
        < full_frame_threshold
    ]
    single_leaf_rows = [
        row
        for row in rows
        if _parse_int(row.get("truth_instances", 1), "truth_instances") == 1
    ]
    multi_leaf_rows = [
        row
        for row in rows
        if _parse_int(row.get("truth_instances", 1), "truth_instances") > 1
    ]

    overall_summary = summarize_regime("overall", rows)
    full_frame_summary = summarize_regime("full_frame_leaves", full_frame_rows)
    framed_summary = summarize_regime("framed_background_leaves", framed_rows)
    single_leaf_summary = summarize_regime("single_leaf_scenes", single_leaf_rows)
    multi_leaf_summary = summarize_regime("multi_leaf_scenes", multi_leaf_rows)

    full_frame_passed = (
        full_frame_summary.image_count == 0
        or full_frame_summary.mean_leaf_pixel_recall >= min_full_frame_recall
    )
    framed_background_passed = (
        framed_summary.image_count == 0
        or framed_summary.mean_leaf_pixel_recall >= min_framed_recall
    )
    passed = full_frame_passed and framed_background_passed

    return {
        "full_frame_threshold": float(full_frame_threshold),
        "regimes": {
            "overall": overall_summary.to_dict(),
            "full_frame_leaves": full_frame_summary.to_dict(),
            "framed_background_leaves": framed_summary.to_dict(),
            "single_leaf_scenes": single_leaf_summary.to_dict(),
            "multi_leaf_scenes": multi_leaf_summary.to_dict(),
        },
        "thresholds": {
            "min_full_frame_recall": float(min_full_frame_recall),
            "min_framed_recall": float(min_framed_recall),
        },
        "full_frame_passed": full_frame_passed,
        "framed_background_passed": framed_background_passed,
        "passed": passed,
    }
