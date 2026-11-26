"""Unit tests for hard negative mining and full-frame label auditing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.dataset.mine_segmentation_hard_cases import build_parser, main
from src.data.hard_negative_mining import (
    PolygonFrameStats,
    audit_full_frame_labels,
    compute_polygon_area_ratio,
    mine_inference_hard_cases,
)


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "image_id",
        "relative_path",
        "class",
        "status",
        "reliability_status",
        "rejection_reason",
        "quality_gate_reasons",
        "confidence",
        "mask_area_ratio",
        "bbox_area_ratio",
        "mask_bbox_ratio",
        "normalized_perimeter",
        "num_proposals",
        "eligible_proposals",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_compute_polygon_area_ratio_shoelace() -> None:
    unit_square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert compute_polygon_area_ratio(unit_square) == pytest.approx(1.0)

    triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert compute_polygon_area_ratio(triangle) == pytest.approx(0.5)

    centered_box = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    assert compute_polygon_area_ratio(centered_box) == pytest.approx(0.25)

    assert compute_polygon_area_ratio([(0.0, 0.0), (1.0, 1.0)]) == 0.0


def test_polygon_frame_stats_is_frozen() -> None:
    stats = PolygonFrameStats(
        image_id="img_001",
        split="train",
        instance_count=1,
        max_area_ratio=0.95,
        touches_all_borders=True,
        is_full_frame=True,
        border_touch_count=4,
    )
    with pytest.raises(AttributeError):
        stats.is_full_frame = False  # type: ignore[misc]


def test_audit_full_frame_labels_handles_background_normal_and_full_frame(tmp_path: Path) -> None:
    train_dir = tmp_path / "labels" / "train"
    val_dir = tmp_path / "labels" / "val"
    test_dir = tmp_path / "labels" / "test"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    # Empty background label
    (train_dir / "bg_001.txt").write_text("", encoding="utf-8")
    # Normal leaf polygon (area = 0.25, touches 0 borders)
    (train_dir / "leaf_normal.txt").write_text(
        "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
        encoding="utf-8",
    )
    # Full-frame polygon (area = 0.9604 >= 0.90, touches all 4 borders within 0.01)
    (train_dir / "leaf_full.txt").write_text(
        "0 0.01 0.01 0.99 0.01 0.99 0.99 0.01 0.99\n",
        encoding="utf-8",
    )
    # Val split with 1 full-frame polygon touching 4 borders
    (val_dir / "val_full.txt").write_text(
        "0 0.0 0.0 1.0 0.0 1.0 1.0 0.0 1.0\n",
        encoding="utf-8",
    )
    # Test split with 1 normal polygon
    (test_dir / "test_ok.txt").write_text(
        "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n",
        encoding="utf-8",
    )

    result = audit_full_frame_labels(tmp_path, full_frame_threshold=0.90, border_margin=0.01)

    train_stats = result["splits"]["train"]
    assert train_stats["total_images"] == 3
    assert train_stats["background_images"] == 1
    assert train_stats["full_frame_images"] == 1
    assert train_stats["full_frame_ratio"] == pytest.approx(1 / 3)
    assert train_stats["touching_all_borders_count"] == 1
    assert len(train_stats["top_full_frame_examples"]) == 1
    assert train_stats["top_full_frame_examples"][0]["image_id"] == "leaf_full"
    assert train_stats["top_full_frame_examples"][0]["is_full_frame"] is True
    assert train_stats["top_full_frame_examples"][0]["touches_all_borders"] is True
    assert train_stats["top_full_frame_examples"][0]["border_touch_count"] == 4

    val_stats = result["splits"]["val"]
    assert val_stats["total_images"] == 1
    assert val_stats["full_frame_images"] == 1
    assert val_stats["full_frame_ratio"] == pytest.approx(1.0)

    test_stats = result["splits"]["test"]
    assert test_stats["total_images"] == 1
    assert test_stats["full_frame_images"] == 0

    totals = result["totals"]
    assert totals["total_images"] == 5
    assert totals["background_images"] == 1
    assert totals["full_frame_images"] == 2
    assert totals["touching_all_borders_count"] == 2


def test_mine_inference_hard_cases_categorizes_and_limits_top_k(tmp_path: Path) -> None:
    manifest_csv = tmp_path / "manifest.csv"
    _write_manifest(
        manifest_csv,
        [
            {
                "image_id": "img_reliable",
                "relative_path": "healthy/img_reliable.jpg",
                "class": "healthy",
                "status": "processed",
                "reliability_status": "reliable",
                "rejection_reason": "",
                "quality_gate_reasons": "[]",
                "confidence": "0.95",
                "mask_area_ratio": "0.55",
                "bbox_area_ratio": "0.70",
                "mask_bbox_ratio": "0.78",
                "normalized_perimeter": "4.2",
                "num_proposals": "1",
                "eligible_proposals": "1",
            },
            {
                "image_id": "img_full_1",
                "relative_path": "rust/img_full_1.jpg",
                "class": "common_rust",
                "status": "processed",
                "reliability_status": "failed",
                "rejection_reason": "mask_near_full_image",
                "quality_gate_reasons": '["mask_near_full_image"]',
                "confidence": "0.88",
                "mask_area_ratio": "0.94",
                "bbox_area_ratio": "0.98",
                "mask_bbox_ratio": "0.96",
                "normalized_perimeter": "4.0",
                "num_proposals": "1",
                "eligible_proposals": "0",
            },
            {
                "image_id": "img_full_2",
                "relative_path": "rust/img_full_2.jpg",
                "class": "common_rust",
                "status": "processed",
                "reliability_status": "uncertain",
                "rejection_reason": "large_mask_low_compactness",
                "quality_gate_reasons": '["large_mask_low_compactness"]',
                "confidence": "0.72",
                "mask_area_ratio": "0.85",
                "bbox_area_ratio": "0.92",
                "mask_bbox_ratio": "0.92",
                "normalized_perimeter": "7.5",
                "num_proposals": "1",
                "eligible_proposals": "0",
            },
            {
                "image_id": "img_high_conf_rej",
                "relative_path": "blight/img_high_conf_rej.jpg",
                "class": "blight",
                "status": "processed",
                "reliability_status": "failed",
                "rejection_reason": "invalid_mask",
                "quality_gate_reasons": '["invalid_mask"]',
                "confidence": "0.91",
                "mask_area_ratio": "0.35",
                "bbox_area_ratio": "0.60",
                "mask_bbox_ratio": "0.58",
                "normalized_perimeter": "6.1",
                "num_proposals": "2",
                "eligible_proposals": "0",
            },
            {
                "image_id": "img_no_det",
                "relative_path": "gray/img_no_det.jpg",
                "class": "gray_leaf_spot",
                "status": "processed",
                "reliability_status": "failed",
                "rejection_reason": "no_proposals",
                "quality_gate_reasons": '["no_proposals"]',
                "confidence": "",
                "mask_area_ratio": "",
                "bbox_area_ratio": "",
                "mask_bbox_ratio": "",
                "normalized_perimeter": "",
                "num_proposals": "0",
                "eligible_proposals": "0",
            },
        ],
    )

    summary = mine_inference_hard_cases(manifest_csv, top_k=2)

    assert summary["total_rows"] == 5
    assert summary["reliability_status_counts"] == {"reliable": 1, "uncertain": 1, "failed": 3}
    assert summary["rejection_reason_counts"]["no_proposals"] == 1
    assert summary["quality_gate_reason_counts"]["invalid_mask"] == 1

    assert summary["category_counts"]["near_full_frame_suspects"] == 2
    assert summary["category_counts"]["high_confidence_rejected"] == 3
    assert summary["category_counts"]["no_detection_failures"] == 1

    near_full = summary["candidates"]["near_full_frame_suspects"]
    assert [c["image_id"] for c in near_full] == ["img_full_1", "img_full_2"]

    high_conf = summary["candidates"]["high_confidence_rejected"]
    assert len(high_conf) == 2
    assert high_conf[0]["image_id"] == "img_high_conf_rej"

    no_det = summary["candidates"]["no_detection_failures"]
    assert [c["image_id"] for c in no_det] == ["img_no_det"]


def test_cli_mine_segmentation_hard_cases_writes_outputs(tmp_path: Path) -> None:
    dataset_root = tmp_path / "detector_dataset"
    train_dir = dataset_root / "labels" / "train"
    train_dir.mkdir(parents=True)
    (train_dir / "img_1.txt").write_text("0 0.0 0.0 1.0 0.0 1.0 1.0 0.0 1.0\n", encoding="utf-8")

    manifest_csv = tmp_path / "manifest.csv"
    _write_manifest(
        manifest_csv,
        [
            {
                "image_id": "cand_1",
                "relative_path": "a/cand_1.jpg",
                "class": "healthy",
                "status": "processed",
                "reliability_status": "failed",
                "rejection_reason": "no_proposals",
                "quality_gate_reasons": '["no_proposals"]',
                "confidence": "",
                "mask_area_ratio": "",
                "bbox_area_ratio": "",
                "mask_bbox_ratio": "",
                "normalized_perimeter": "",
                "num_proposals": "0",
                "eligible_proposals": "0",
            }
        ],
    )
    output_dir = tmp_path / "out"

    parser = build_parser()
    assert parser.get_default("full_frame_threshold") == 0.90
    assert parser.get_default("top_k") == 100

    main(
        [
            "--dataset-root",
            str(dataset_root),
            "--inference-manifest",
            str(manifest_csv),
            "--output-dir",
            str(output_dir),
            "--full-frame-threshold",
            "0.90",
            "--top-k",
            "10",
        ]
    )

    summary_path = output_dir / "phase1_hard_cases_summary.json"
    candidates_path = output_dir / "hard_case_candidates.csv"
    assert summary_path.is_file()
    assert candidates_path.is_file()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["inference_manifest_found"] is True
    assert payload["label_audit"]["totals"]["full_frame_images"] == 1
    assert payload["inference_mining"]["category_counts"]["no_detection_failures"] == 1

    with candidates_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["category"] == "no_detection_failures"
    assert rows[0]["image_id"] == "cand_1"
