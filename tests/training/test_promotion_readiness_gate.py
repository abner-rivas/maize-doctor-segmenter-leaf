"""Unit and CLI tests for the Phase 4 pre-promotion readiness gate."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.pipeline.evaluate_promotion_readiness import main as evaluate_cli_main
from src.training.promotion_readiness_gate import (
    DEFAULT_BASELINE_VAL_MASK_MAP50_95,
    DEFAULT_MAX_MAP50_95_DROP,
    DEFAULT_MAX_NEGATIVE_FPR,
    DEFAULT_MIN_FRAMED_RECALL,
    DEFAULT_MIN_FULL_FRAME_RECALL,
    evaluate_promotion_readiness,
    format_promotion_readiness_markdown,
)


def test_evaluate_promotion_readiness_ready() -> None:
    report = evaluate_promotion_readiness(
        negative_fpr=0.0,
        candidate_val_mask_map50_95=0.938,
        full_frame_leaf_recall=0.96,
        framed_background_leaf_recall=0.95,
        full_frame_dice=0.96,
        framed_background_dice=0.95,
    )

    assert report.passed is True
    assert report.status == "ready_for_promotion"
    assert report.failed_criteria == []
    assert report.criteria["negative_fpr_gate"]["passed"] is True
    assert report.criteria["val_map_non_regression_gate"]["passed"] is True
    assert report.criteria["disaggregated_regime_gate"]["passed"] is True
    payload = report.to_dict()
    assert payload["status"] == "ready_for_promotion"
    assert payload["summary_metrics"]["negative_fpr"] == 0.0
    assert payload["summary_metrics"]["baseline_val_mask_map50_95"] == (
        DEFAULT_BASELINE_VAL_MASK_MAP50_95
    )


def test_evaluate_promotion_readiness_blocks_high_negative_fpr() -> None:
    report = evaluate_promotion_readiness(
        negative_fpr=0.10,
        candidate_val_mask_map50_95=0.938,
        full_frame_leaf_recall=0.96,
        framed_background_leaf_recall=0.95,
    )

    assert report.passed is False
    assert report.status == "blocked"
    assert report.failed_criteria == ["negative_fpr_gate"]
    assert report.criteria["negative_fpr_gate"]["passed"] is False
    assert report.criteria["negative_fpr_gate"]["threshold"] == DEFAULT_MAX_NEGATIVE_FPR


def test_evaluate_promotion_readiness_blocks_val_map_regression() -> None:
    report = evaluate_promotion_readiness(
        negative_fpr=0.0,
        candidate_val_mask_map50_95=0.910,
        full_frame_leaf_recall=0.96,
        framed_background_leaf_recall=0.95,
    )

    assert report.passed is False
    assert report.status == "blocked"
    assert report.failed_criteria == ["val_map_non_regression_gate"]
    assert report.criteria["val_map_non_regression_gate"]["passed"] is False
    expected_min = DEFAULT_BASELINE_VAL_MASK_MAP50_95 - DEFAULT_MAX_MAP50_95_DROP
    assert abs(report.criteria["val_map_non_regression_gate"]["threshold"] - expected_min) < 1e-9


def test_evaluate_promotion_readiness_blocks_full_frame_recall_drop() -> None:
    report = evaluate_promotion_readiness(
        negative_fpr=0.0,
        candidate_val_mask_map50_95=0.938,
        full_frame_leaf_recall=0.84,
        framed_background_leaf_recall=0.95,
    )

    assert report.passed is False
    assert report.status == "blocked"
    assert report.failed_criteria == ["disaggregated_regime_gate"]
    regime_gate = report.criteria["disaggregated_regime_gate"]
    assert regime_gate["passed"] is False
    assert regime_gate["full_frame_leaf_recall"]["passed"] is False
    assert regime_gate["full_frame_leaf_recall"]["threshold"] == DEFAULT_MIN_FULL_FRAME_RECALL
    assert regime_gate["framed_background_leaf_recall"]["passed"] is True
    assert regime_gate["framed_background_leaf_recall"]["threshold"] == DEFAULT_MIN_FRAMED_RECALL


def test_format_promotion_readiness_markdown_contains_verdict_and_table() -> None:
    report = evaluate_promotion_readiness(
        negative_fpr=0.0,
        candidate_val_mask_map50_95=0.938,
        full_frame_leaf_recall=0.96,
        framed_background_leaf_recall=0.95,
    )
    markdown = format_promotion_readiness_markdown(report)

    assert "ready_for_promotion" in markdown
    assert "`negative_fpr_gate`" in markdown
    assert "`val_map_non_regression_gate`" in markdown
    assert "`disaggregated_regime_gate`" in markdown
    assert "`PASS`" in markdown

    blocked = evaluate_promotion_readiness(
        negative_fpr=0.10,
        candidate_val_mask_map50_95=0.910,
        full_frame_leaf_recall=0.80,
        framed_background_leaf_recall=0.80,
    )
    blocked_md = format_promotion_readiness_markdown(blocked)
    assert "blocked" in blocked_md
    assert "`FAIL`" in blocked_md


def _create_synthetic_cli_workspace(
    tmp_path: Path,
    *,
    negative_fpr: float,
    mask_map50_95: float,
) -> tuple[Path, Path, Path]:
    output_root = tmp_path / "outputs"
    dataset_root = tmp_path / "dataset"
    report_dir = tmp_path / "report_out"

    cal_dir = output_root / "leaf_detection" / "quality_gate_negative_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "summary.json").write_text(
        json.dumps(
            {
                "after_foliage_gate": {
                    "negative_fpr": negative_fpr,
                    "min_foliage_ratio": 0.15,
                }
            }
        ),
        encoding="utf-8",
    )

    reports_dir = output_root / "leaf_detection" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "run_evolution_report.json").write_text(
        json.dumps(
            {
                "promoted_checkpoint": {
                    "epoch_history": {
                        "best_epoch_metrics": {
                            "mask_map50_95": mask_map50_95,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    images_dir = dataset_root / "images" / "val"
    labels_dir = dataset_root / "labels" / "val"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    green_leaf = Image.new("RGB", (64, 64), (40, 140, 40))
    green_leaf.save(images_dir / "leaf_full.jpg")
    (labels_dir / "leaf_full.txt").write_text(
        "0 0.01 0.01 0.99 0.01 0.99 0.99 0.01 0.99\n",
        encoding="utf-8",
    )

    green_leaf.save(images_dir / "leaf_framed.jpg")
    (labels_dir / "leaf_framed.txt").write_text(
        "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
        encoding="utf-8",
    )
    return output_root, dataset_root, report_dir


def test_evaluate_promotion_readiness_cli_ready_and_blocked(tmp_path: Path) -> None:
    ready_out, ready_data, ready_report = _create_synthetic_cli_workspace(
        tmp_path / "case_ready",
        negative_fpr=0.0,
        mask_map50_95=0.93806,
    )
    exit_code = evaluate_cli_main(
        [
            "--output-root",
            str(ready_out),
            "--dataset-root",
            str(ready_data),
            "--report-dir",
            str(ready_report),
        ]
    )
    assert exit_code == 0
    summary_file = ready_report / "readiness_summary.json"
    markdown_file = ready_report / "readiness_report.md"
    assert summary_file.is_file()
    assert markdown_file.is_file()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["status"] == "ready_for_promotion"
    assert summary["passed"] is True
    assert summary["disaggregated_counts"]["full_frame_total"] == 1
    assert summary["disaggregated_counts"]["framed_background_total"] == 1

    blocked_out, blocked_data, blocked_report = _create_synthetic_cli_workspace(
        tmp_path / "case_blocked",
        negative_fpr=0.10,
        mask_map50_95=0.93806,
    )
    blocked_exit = evaluate_cli_main(
        [
            "--output-root",
            str(blocked_out),
            "--dataset-root",
            str(blocked_data),
            "--report-dir",
            str(blocked_report),
        ]
    )
    assert blocked_exit == 1
    blocked_summary = json.loads(
        (blocked_report / "readiness_summary.json").read_text(encoding="utf-8")
    )
    assert blocked_summary["status"] == "blocked"
    assert blocked_summary["failed_criteria"] == ["negative_fpr_gate"]
