"""Pruebas del reporte automático de evolución por run y trazabilidad en promoción."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from src.training.checkpoint_promotion import (
    extract_checkpoint_provenance_summary,
    promote_checkpoint,
    read_registry,
)
from src.training.run_report import (
    AUGMENTATION_KEYS,
    compare_against_baseline,
    format_run_report_markdown,
    inspect_checkpoint_report,
    parse_results_table,
    parse_ultralytics_results_csv,
)


def _sample_epoch_rows() -> list[dict[str, Any]]:
    return [
        {
            "                  epoch": 1,
            "   metrics/mAP50(B)": 0.70,
            "metrics/mAP50-95(B)": 0.60,
            "   metrics/mAP50(M)": 0.68,
            "metrics/mAP50-95(M)": 0.55,
            "metrics/precision(M)": 0.80,
            "   metrics/recall(M)": 0.72,
            "     train/seg_loss": 1.40,
            "       val/seg_loss": 1.10,
        },
        {
            "                  epoch": 2,
            "   metrics/mAP50(B)": 0.92,
            "metrics/mAP50-95(B)": 0.88,
            "   metrics/mAP50(M)": 0.91,
            "metrics/mAP50-95(M)": 0.85,
            "metrics/precision(M)": 0.94,
            "   metrics/recall(M)": 0.89,
            "     train/seg_loss": 0.62,
            "       val/seg_loss": 0.48,
        },
        {
            "                  epoch": 3,
            "   metrics/mAP50(B)": 0.90,
            "metrics/mAP50-95(B)": 0.85,
            "   metrics/mAP50(M)": 0.89,
            "metrics/mAP50-95(M)": 0.82,
            "metrics/precision(M)": 0.93,
            "   metrics/recall(M)": 0.87,
            "     train/seg_loss": 0.55,
            "       val/seg_loss": 0.52,
        },
    ]


def _write_synthetic_checkpoint(
    path: Path,
    *,
    mask_map50_95_best: float = 0.85,
    include_train_results: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "date": "2026-11-26T10:00:00",
        "version": "8.4.104",
        "train_args": {
            "epochs": 3,
            "batch": 16,
            "imgsz": 640,
            "seed": 42,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "lrf": 0.01,
            "patience": 20,
            "deterministic": True,
            "name": "yolo26n_seg_test",
            "degrees": 15.0,
            "flipud": 0.5,
            "fliplr": 0.5,
            "mosaic": 1.0,
            "close_mosaic": 10,
            "copy_paste": 0.1,
            "mixup": 0.0,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "translate": 0.1,
            "scale": 0.5,
            "erasing": 0.4,
            "mask_ratio": 4,
            "overlap_mask": True,
        },
        "train_metrics": {
            "metrics/precision(B)": 0.95,
            "metrics/recall(B)": 0.90,
            "metrics/mAP50(B)": 0.92,
            "metrics/mAP50-95(B)": 0.88,
            "metrics/precision(M)": 0.94,
            "metrics/recall(M)": 0.89,
            "metrics/mAP50(M)": 0.91,
            "metrics/mAP50-95(M)": mask_map50_95_best,
            "val/seg_loss": 0.48,
        },
    }
    if include_train_results:
        payload["train_results"] = {
            "epoch": [1, 2, 3],
            "metrics/mAP50(B)": [0.70, 0.92, 0.90],
            "metrics/mAP50-95(B)": [0.60, 0.88, 0.85],
            "metrics/mAP50(M)": [0.68, 0.91, 0.89],
            "metrics/mAP50-95(M)": [0.55, mask_map50_95_best, mask_map50_95_best - 0.03],
            "metrics/precision(M)": [0.80, 0.94, 0.93],
            "metrics/recall(M)": [0.72, 0.89, 0.87],
            "train/seg_loss": [1.40, 0.62, 0.55],
            "val/seg_loss": [1.10, 0.48, 0.52],
        }
    torch.save(payload, path)
    return path


def _write_results_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_parse_results_table_computes_best_epoch_and_evolution() -> None:
    parsed = parse_results_table(_sample_epoch_rows())
    assert parsed["epochs_completed"] == 3
    assert parsed["best_epoch"] == 2
    assert parsed["first_epoch_metrics"]["epoch"] == 1
    assert parsed["best_epoch_metrics"]["mask_map50_95"] == pytest.approx(0.85)
    assert parsed["last_epoch_metrics"]["epoch"] == 3
    assert parsed["evolution"] == {
        "mask_map50_95_gain": pytest.approx(0.30),
        "mask_map50_gain": pytest.approx(0.23),
        "box_map50_95_gain": pytest.approx(0.28),
        "val_seg_loss_drop": pytest.approx(0.62),
    }


def test_parse_results_table_handles_empty_sequence() -> None:
    parsed = parse_results_table([])
    assert parsed["epochs_completed"] == 0
    assert parsed["best_epoch"] is None
    assert parsed["evolution"] is None


def test_parse_ultralytics_results_csv(tmp_path: Path) -> None:
    csv_path = _write_results_csv(tmp_path / "results.csv", _sample_epoch_rows())
    parsed = parse_ultralytics_results_csv(csv_path)
    assert parsed["epochs_completed"] == 3
    assert parsed["best_epoch"] == 2
    assert parsed["best_epoch_metrics"]["mask_recall"] == pytest.approx(0.89)


def test_inspect_checkpoint_report_reads_synthetic_checkpoint(tmp_path: Path) -> None:
    ckpt_path = _write_synthetic_checkpoint(tmp_path / "run" / "weights" / "best.pt")
    report = inspect_checkpoint_report(ckpt_path)

    assert report["checkpoint"]["path"] == str(ckpt_path.resolve())
    assert len(report["checkpoint"]["sha256"]) == 64
    assert report["checkpoint"]["ultralytics_version"] == "8.4.104"
    assert report["training_hyperparameters"]["optimizer"] == "AdamW"
    assert report["training_hyperparameters"]["seed"] == 42
    assert set(report["augmentation_config"].keys()) == set(AUGMENTATION_KEYS)
    assert report["final_train_metrics"]["metrics/mAP50-95(M)"] == pytest.approx(0.85)
    assert report["epoch_history"]["best_epoch"] == 2
    assert report["epoch_history"]["epochs_completed"] == 3


def test_inspect_checkpoint_report_falls_back_to_results_csv(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    ckpt_path = _write_synthetic_checkpoint(
        run_dir / "weights" / "best.pt",
        include_train_results=False,
    )
    _write_results_csv(run_dir / "results.csv", _sample_epoch_rows())

    report = inspect_checkpoint_report(ckpt_path)
    assert report["epoch_history"]["epochs_completed"] == 3
    assert report["epoch_history"]["best_epoch"] == 2


def test_compare_against_baseline_and_markdown_formatting(tmp_path: Path) -> None:
    base_ckpt = _write_synthetic_checkpoint(
        tmp_path / "base" / "weights" / "best.pt",
        mask_map50_95_best=0.85,
    )
    cand_ckpt = _write_synthetic_checkpoint(
        tmp_path / "cand" / "weights" / "best.pt",
        mask_map50_95_best=0.91,
    )
    baseline = inspect_checkpoint_report(base_ckpt)
    candidate = inspect_checkpoint_report(cand_ckpt)

    comparison = compare_against_baseline(candidate, baseline)
    assert comparison["mask_map50_95_delta"] == pytest.approx(0.06)
    assert comparison["improved"] is True

    regressed = compare_against_baseline(baseline, candidate)
    assert regressed["mask_map50_95_delta"] == pytest.approx(-0.06)
    assert regressed["improved"] is False

    candidate["baseline_comparison"] = comparison
    md = format_run_report_markdown(candidate)
    assert "Training Hyperparameters" in md
    assert "Data Augmentation Config" in md
    assert "Epoch Evolution" in md
    assert "Baseline Comparison" in md


def test_promote_checkpoint_includes_training_report_for_real_checkpoint(tmp_path: Path) -> None:
    source = (
        tmp_path
        / "leaf_detection"
        / "segmenter"
        / "yolo26n_seg_baseline"
        / "weights"
        / "best.pt"
    )
    _write_synthetic_checkpoint(source)
    registry = promote_checkpoint(tmp_path)

    assert "training_report" in registry
    assert registry["training_report"]["epoch_history"]["best_epoch"] == 2
    assert read_registry(tmp_path) == registry

    fake_path = tmp_path / "fake.pt"
    fake_path.write_bytes(b"not-a-pytorch-checkpoint")
    assert extract_checkpoint_provenance_summary(fake_path) is None


def test_report_leaf_segmentation_runs_cli(tmp_path: Path) -> None:
    promoted_src = (
        tmp_path
        / "leaf_detection"
        / "segmenter"
        / "yolo26n_seg_baseline"
        / "weights"
        / "best.pt"
    )
    _write_synthetic_checkpoint(promoted_src, mask_map50_95_best=0.85)
    promote_checkpoint(tmp_path)

    exp_run = (
        tmp_path
        / "leaf_detection"
        / "segmenter"
        / "yolo26n_seg_source_balanced"
        / "weights"
        / "best.pt"
    )
    _write_synthetic_checkpoint(exp_run, mask_map50_95_best=0.90)

    csv_only_run = tmp_path / "leaf_detection" / "segmenter" / "yolo26n_seg_csv_only"
    _write_results_csv(csv_only_run / "results.csv", _sample_epoch_rows())

    report_dir = tmp_path / "reports"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/pipeline/report_leaf_segmentation_runs.py",
            "--output-root",
            str(tmp_path),
            "--report-dir",
            str(report_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["runs_count"] == 3
    assert cli_summary["has_promoted_checkpoint"] is True

    json_report = report_dir / "run_evolution_report.json"
    md_report = report_dir / "run_evolution_report.md"
    assert json_report.is_file()
    assert md_report.is_file()

    payload = json.loads(json_report.read_text(encoding="utf-8"))
    assert payload["comparisons"]["yolo26n_seg_source_balanced"]["improved"] is True
    assert "yolo26n_seg_source_balanced" in md_report.read_text(encoding="utf-8")
