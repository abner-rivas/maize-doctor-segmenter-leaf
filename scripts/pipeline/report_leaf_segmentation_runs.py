#!/usr/bin/env python3
"""Genera reportes de evolución y comparativa de runs de segmentación de hojas."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_output_root
from src.training.checkpoint_promotion import promoted_checkpoint_path
from src.training.run_report import (
    compare_against_baseline,
    format_run_report_markdown,
    inspect_checkpoint_report,
    parse_ultralytics_results_csv,
    write_json_atomic,
    write_text_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    """Construye la CLI de reporte de evolución por run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    return parser


def _collect_run_report(run_dir: Path) -> dict[str, Any] | None:
    """Inspecciona un directorio de run bajo ``segmenter/``."""
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    if best_pt.is_file():
        report = inspect_checkpoint_report(best_pt)
        report["run_name"] = run_dir.name
        report["run_dir"] = str(run_dir.resolve())
        if results_csv.is_file():
            report["results_csv"] = str(results_csv.resolve())
            if report["epoch_history"]["epochs_completed"] == 0:
                report["epoch_history"] = parse_ultralytics_results_csv(results_csv)
        return report

    if results_csv.is_file():
        return {
            "run_name": run_dir.name,
            "run_dir": str(run_dir.resolve()),
            "results_csv": str(results_csv.resolve()),
            "checkpoint": None,
            "training_hyperparameters": {},
            "augmentation_config": {},
            "final_train_metrics": {},
            "epoch_history": parse_ultralytics_results_csv(results_csv),
        }

    return None


def generate_runs_report(output_root: Path, report_dir: Path) -> dict[str, Any]:
    """Inspecciona runs y checkpoint promovido, compara contra baseline y guarda artefactos."""
    promoted_path = promoted_checkpoint_path(output_root)
    promoted_report: dict[str, Any] | None = None
    if promoted_path.is_file():
        promoted_report = inspect_checkpoint_report(promoted_path)
        promoted_report["run_name"] = "promoted_checkpoint"

    segmenter_root = output_root / "leaf_detection" / "segmenter"
    runs: list[dict[str, Any]] = []
    if segmenter_root.is_dir():
        for run_dir in sorted(p for p in segmenter_root.iterdir() if p.is_dir()):
            run_report = _collect_run_report(run_dir)
            if run_report is not None:
                runs.append(run_report)

    baseline_report: dict[str, Any] | None = promoted_report
    baseline_name: str | None = "promoted_checkpoint" if promoted_report is not None else None
    if baseline_report is None:
        for run in runs:
            if run["run_name"] == "yolo26n_seg_baseline":
                baseline_report = run
                baseline_name = "yolo26n_seg_baseline"
                break
        if baseline_report is None and runs:
            baseline_report = runs[0]
            baseline_name = str(runs[0]["run_name"])

    comparisons: dict[str, dict[str, Any]] = {}
    if baseline_report is not None:
        for run in runs:
            comparison = compare_against_baseline(run, baseline_report)
            run["baseline_comparison"] = comparison
            comparisons[str(run["run_name"])] = comparison

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(output_root.resolve()),
        "baseline_run": baseline_name,
        "promoted_checkpoint": promoted_report,
        "runs": runs,
        "comparisons": comparisons,
    }

    json_path = report_dir / "run_evolution_report.json"
    md_path = report_dir / "run_evolution_report.md"
    write_json_atomic(json_path, payload)
    write_text_atomic(md_path, format_run_report_markdown(payload))
    return {
        "json_report": str(json_path.resolve()),
        "markdown_report": str(md_path.resolve()),
        "baseline_run": baseline_name,
        "runs_count": len(runs),
        "has_promoted_checkpoint": promoted_report is not None,
    }


def main() -> None:
    """Punto de entrada de la CLI de reportes de segmentación."""
    args = build_parser().parse_args()
    output_root = (args.output_root or get_output_root()).resolve()
    report_dir = (args.report_dir or (output_root / "leaf_detection" / "reports")).resolve()
    summary = generate_runs_report(output_root, report_dir)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
