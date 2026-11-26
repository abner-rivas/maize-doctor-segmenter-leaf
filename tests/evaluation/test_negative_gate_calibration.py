"""Tests for negative-control quality-gate calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.experiments.calibrate_gate_with_negatives import main as cli_main
from src.evaluation.negative_gate_calibration import (
    NEGATIVE_LABEL,
    GateCalibrationError,
    calibrate_gate_with_negatives,
    calibrated_status_with_foliage,
    evaluate_gate_with_negatives,
)
from src.segmentation.quality import SegmentationQualityGateConfig


def _row(
    image_id: str,
    quality: str,
    *,
    area: float = 0.35,
    bbox_ratio: float = 0.90,
    perimeter: float = 4.2,
    foliage_ratio: str = "0.85",
    segmentation_available: str = "True",
) -> dict[str, str]:
    return {
        "image_id": image_id,
        "quality_label": quality,
        "segmentation_available": segmentation_available,
        "fallback_used": "False",
        "eligible_instances": "1",
        "instance_score_margin": "",
        "mask_area_ratio": str(area),
        "mask_bbox_ratio": str(bbox_ratio),
        "normalized_perimeter": str(perimeter),
        "foliage_pixel_ratio": foliage_ratio,
    }


def test_calibrated_status_with_foliage_rejects_low_foliage() -> None:
    gate = SegmentationQualityGateConfig()
    non_leaf = _row("car_01", NEGATIVE_LABEL, foliage_ratio="0.02")
    leaf = _row("leaf_01", "GOOD", foliage_ratio="0.82")
    no_foliage_col = _row("leaf_02", "GOOD", foliage_ratio="")

    assert calibrated_status_with_foliage(non_leaf, gate, min_foliage_ratio=0.0) == "reliable"
    assert calibrated_status_with_foliage(non_leaf, gate, min_foliage_ratio=0.15) == "uncertain"
    assert calibrated_status_with_foliage(leaf, gate, min_foliage_ratio=0.15) == "reliable"
    assert (
        calibrated_status_with_foliage(no_foliage_col, gate, min_foliage_ratio=0.15)
        == "reliable"
    )


def test_calibrated_status_with_foliage_validates_inputs() -> None:
    gate = SegmentationQualityGateConfig()
    with pytest.raises(ValueError, match="min_foliage_ratio"):
        calibrated_status_with_foliage(_row("a", "GOOD"), gate, min_foliage_ratio=1.5)
    with pytest.raises(GateCalibrationError, match="foliage_pixel_ratio"):
        calibrated_status_with_foliage(
            _row("bad_val", "GOOD", foliage_ratio="not_a_float"),
            gate,
            min_foliage_ratio=0.15,
        )


def test_evaluate_gate_with_negatives_controls_fpr() -> None:
    gate = SegmentationQualityGateConfig()
    positives = [
        _row("good_1", "GOOD", foliage_ratio="0.88"),
        _row("good_2", "GOOD", foliage_ratio="0.72"),
        _row(
            "ambig_1",
            "AMBIGUOUS",
            area=0.30,
            bbox_ratio=0.72,
            perimeter=8.50,
            foliage_ratio="0.75",
        ),
    ]
    negatives = [
        _row("neg_car", NEGATIVE_LABEL, foliage_ratio="0.01"),
        _row("neg_sky", NEGATIVE_LABEL, foliage_ratio="0.00"),
        _row("neg_asphalt", NEGATIVE_LABEL, foliage_ratio="0.03"),
        _row("neg_failed", NEGATIVE_LABEL, foliage_ratio="0.00", segmentation_available="False"),
    ]

    before = evaluate_gate_with_negatives(positives, negatives, gate, min_foliage_ratio=0.0)
    assert isinstance(before["negative_fpr"], float)
    assert before["negative_fpr"] > 0.0
    assert before["negative_false_reliable"] == 3
    assert before["negative_rejected"] == 1
    assert before["passes_fpr_target"] is False
    assert before["negative_false_reliable_ids"] == ["neg_car", "neg_sky", "neg_asphalt"]

    after = evaluate_gate_with_negatives(positives, negatives, gate, min_foliage_ratio=0.15)
    assert after["negative_fpr"] == 0.0
    assert after["negative_false_reliable"] == 0
    assert after["negative_rejected"] == 4
    assert after["good_mask_coverage"] == 1.0
    assert after["positive_false_reliable"] == 0
    assert after["combined_false_reliable"] == 0
    assert after["combined_reliability_precision"] == 1.0
    assert after["passes_fpr_target"] is True


def test_calibrate_gate_with_negatives_prefers_015_on_tie() -> None:
    positives = [
        _row("good_1", "GOOD", foliage_ratio="0.90"),
        _row("good_2", "GOOD", foliage_ratio="0.82"),
    ]
    negatives = [
        _row("neg_1", NEGATIVE_LABEL, foliage_ratio="0.01"),
        _row("neg_2", NEGATIVE_LABEL, foliage_ratio="0.04"),
    ]
    recommended, sweep = calibrate_gate_with_negatives(positives, negatives)
    assert len(sweep) == 5
    assert recommended["min_foliage_ratio"] == 0.15
    assert recommended["negative_fpr"] == 0.0
    assert recommended["good_mask_coverage"] == 1.0
    assert recommended["passes_fpr_target"] is True


def test_cli_generates_summary_json(tmp_path: Path) -> None:
    dataset_root = tmp_path / "detector_dataset"
    images_dir = dataset_root / "images" / "val"
    labels_dir = dataset_root / "labels" / "val"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    for idx in range(3):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:, :] = (40, 145, 45)
        Image.fromarray(arr, mode="RGB").save(images_dir / f"leaf_{idx}.jpg")
        (labels_dir / f"leaf_{idx}.txt").write_text(
            "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
            encoding="utf-8",
        )

    output_dir = tmp_path / "out"
    cli_main(
        [
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(output_dir),
            "--max-negative-fpr",
            "0.02",
        ]
    )

    summary_path = output_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["positive_val_count"] == 3
    assert summary["negative_control_count"] == 50
    assert summary["before_foliage_gate"]["negative_fpr"] == 1.0
    assert summary["after_foliage_gate"]["negative_fpr"] == 0.0
    assert summary["after_foliage_gate"]["good_mask_coverage"] == 1.0
    assert summary["after_foliage_gate"]["passes_fpr_target"] is True
