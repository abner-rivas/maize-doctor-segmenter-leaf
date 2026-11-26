"""Pruebas unitarias para métricas desagregadas full-frame vs fondo complejo."""

from __future__ import annotations

import json

import pytest

from src.evaluation.disaggregated_segmentation_metrics import (
    DEFAULT_FULL_FRAME_AREA_THRESHOLD,
    RegimeSummary,
    disaggregate_segmentation_rows,
    summarize_regime,
)
from src.evaluation.segmentation_downstream import MaskPair, image_metrics, rasterize_polygons


def _make_row(
    *,
    truth_area_fraction: float | str,
    leaf_pixel_recall: float | str,
    leaf_pixel_precision: float | str = 0.90,
    iou: float | str = 0.85,
    dice: float | str = 0.92,
    under_segmentation_ratio: float | str | None = None,
    over_segmentation_ratio: float | str = 0.10,
    detected: bool | str = True,
    truth_instances: int | str = 1,
) -> dict[str, object]:
    if under_segmentation_ratio is None and isinstance(leaf_pixel_recall, (int, float)):
        under_segmentation_ratio = 1.0 - float(leaf_pixel_recall)
    return {
        "detected": detected,
        "iou": iou,
        "dice": dice,
        "leaf_pixel_recall": leaf_pixel_recall,
        "leaf_pixel_precision": leaf_pixel_precision,
        "under_segmentation_ratio": (
            0.0 if under_segmentation_ratio is None else under_segmentation_ratio
        ),
        "over_segmentation_ratio": over_segmentation_ratio,
        "truth_area_fraction": truth_area_fraction,
        "truth_instances": truth_instances,
    }


def test_disaggregates_full_frame_framed_and_leaf_count_regimes() -> None:
    rows = [
        # Boundary 0.90 -> full_frame_leaves, single_leaf
        _make_row(
            truth_area_fraction=0.90,
            leaf_pixel_recall=0.96,
            iou=0.90,
            dice=0.95,
            truth_instances=1,
        ),
        # > 0.90 -> full_frame_leaves, multi_leaf
        _make_row(
            truth_area_fraction=0.98,
            leaf_pixel_recall=0.92,
            iou=0.88,
            dice=0.93,
            truth_instances=2,
        ),
        # < 0.90 -> framed_background_leaves, single_leaf
        _make_row(
            truth_area_fraction=0.45,
            leaf_pixel_recall=0.88,
            iou=0.80,
            dice=0.89,
            truth_instances=1,
        ),
        # < 0.90 -> framed_background_leaves, multi_leaf
        _make_row(
            truth_area_fraction=0.30,
            leaf_pixel_recall=0.86,
            iou=0.76,
            dice=0.86,
            truth_instances=3,
        ),
    ]

    report = disaggregate_segmentation_rows(rows)

    assert report["full_frame_threshold"] == pytest.approx(DEFAULT_FULL_FRAME_AREA_THRESHOLD)
    regimes = report["regimes"]
    assert regimes["overall"]["image_count"] == 4
    assert regimes["full_frame_leaves"]["image_count"] == 2
    assert regimes["framed_background_leaves"]["image_count"] == 2
    assert regimes["single_leaf_scenes"]["image_count"] == 2
    assert regimes["multi_leaf_scenes"]["image_count"] == 2

    assert regimes["full_frame_leaves"]["mean_leaf_pixel_recall"] == pytest.approx(0.94)
    assert regimes["framed_background_leaves"]["mean_leaf_pixel_recall"] == pytest.approx(0.87)
    assert regimes["single_leaf_scenes"]["mean_iou"] == pytest.approx(0.85)
    assert regimes["multi_leaf_scenes"]["mean_iou"] == pytest.approx(0.82)

    assert report["full_frame_passed"] is True
    assert report["framed_background_passed"] is True
    assert report["passed"] is True
    json.dumps(report)


def test_fails_when_full_frame_leaves_regress_below_threshold() -> None:
    rows = [
        # Simulates an aggressive large-object gate clipping full-frame leaves.
        _make_row(
            truth_area_fraction=0.95,
            leaf_pixel_recall=0.72,
            iou=0.70,
            dice=0.82,
            detected=True,
        ),
        _make_row(
            truth_area_fraction=0.92,
            leaf_pixel_recall=0.0,
            iou=0.0,
            dice=0.0,
            detected=False,
        ),
        # Framed leaves remain healthy.
        _make_row(
            truth_area_fraction=0.40,
            leaf_pixel_recall=0.93,
            iou=0.86,
            dice=0.92,
            detected=True,
        ),
    ]

    report = disaggregate_segmentation_rows(rows)

    assert report["regimes"]["full_frame_leaves"]["detection_rate"] == pytest.approx(0.5)
    assert report["regimes"]["full_frame_leaves"]["mean_leaf_pixel_recall"] == pytest.approx(0.36)
    assert report["full_frame_passed"] is False
    assert report["framed_background_passed"] is True
    assert report["passed"] is False


def test_fails_when_framed_background_leaves_regress_below_threshold() -> None:
    rows = [
        _make_row(truth_area_fraction=0.94, leaf_pixel_recall=0.95),
        _make_row(truth_area_fraction=0.25, leaf_pixel_recall=0.70),
    ]

    report = disaggregate_segmentation_rows(rows)

    assert report["full_frame_passed"] is True
    assert report["framed_background_passed"] is False
    assert report["passed"] is False


def test_handles_empty_rows_and_empty_regimes_safely() -> None:
    empty_summary = summarize_regime("empty", [])
    assert empty_summary == RegimeSummary(
        regime="empty",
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

    empty_report = disaggregate_segmentation_rows([])
    assert empty_report["regimes"]["overall"]["image_count"] == 0
    assert empty_report["regimes"]["overall"]["mean_leaf_pixel_recall"] == 0.0
    assert empty_report["full_frame_passed"] is True
    assert empty_report["framed_background_passed"] is True
    assert empty_report["passed"] is True

    only_framed = disaggregate_segmentation_rows(
        [_make_row(truth_area_fraction=0.50, leaf_pixel_recall=0.91)]
    )
    assert only_framed["regimes"]["full_frame_leaves"]["image_count"] == 0
    assert only_framed["regimes"]["multi_leaf_scenes"]["image_count"] == 0
    assert only_framed["full_frame_passed"] is True
    assert only_framed["framed_background_passed"] is True
    assert only_framed["passed"] is True


def test_accepts_csv_string_values_and_downstream_image_metrics() -> None:
    csv_row = _make_row(
        truth_area_fraction="0.93",
        leaf_pixel_recall="0.94",
        leaf_pixel_precision="0.91",
        iou="0.86",
        dice="0.92",
        under_segmentation_ratio="0.06",
        over_segmentation_ratio="0.09",
        detected="False",
        truth_instances="2",
    )

    full_poly = [(0.01, 0.01), (0.99, 0.01), (0.99, 0.99), (0.01, 0.99)]
    framed_poly = [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]
    downstream_row = image_metrics(
        MaskPair(
            filename="framed.jpg",
            source_dataset="corn",
            orientation="square",
            truth=rasterize_polygons([framed_poly], 64),
            prediction=rasterize_polygons([framed_poly], 64),
            truth_instances=1,
            predicted_instances=1,
            image_width=224,
            image_height=224,
        )
    )
    full_downstream_row = image_metrics(
        MaskPair(
            filename="full.jpg",
            source_dataset="corn",
            orientation="square",
            truth=rasterize_polygons([full_poly], 64),
            prediction=rasterize_polygons([full_poly], 64),
            truth_instances=1,
            predicted_instances=1,
            image_width=224,
            image_height=224,
        )
    )

    report = disaggregate_segmentation_rows([csv_row, downstream_row, full_downstream_row])
    assert report["regimes"]["full_frame_leaves"]["image_count"] == 2
    assert report["regimes"]["full_frame_leaves"]["detected_count"] == 1
    assert report["regimes"]["framed_background_leaves"]["image_count"] == 1
    assert report["regimes"]["multi_leaf_scenes"]["image_count"] == 1
    assert report["passed"] is True


@pytest.mark.parametrize("bad_threshold", [0.0, -0.25, 1.05])
def test_rejects_invalid_full_frame_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValueError, match="full_frame_threshold"):
        disaggregate_segmentation_rows([], full_frame_threshold=bad_threshold)
