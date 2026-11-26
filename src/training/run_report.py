"""Reporte automático de evolución por run de segmentación desde ``best.pt`` y ``results.csv``."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.training.checkpoint_promotion import sha256_file

AUGMENTATION_KEYS: tuple[str, ...] = (
    "degrees",
    "flipud",
    "fliplr",
    "mosaic",
    "close_mosaic",
    "copy_paste",
    "mixup",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "translate",
    "scale",
    "erasing",
    "mask_ratio",
    "overlap_mask",
)

HYPERPARAMETER_KEYS: tuple[str, ...] = (
    "epochs",
    "batch",
    "imgsz",
    "seed",
    "optimizer",
    "lr0",
    "lrf",
    "patience",
    "deterministic",
    "name",
)

_METRIC_COLUMN_MAP: tuple[tuple[str, str], ...] = (
    ("box_map50", "metrics/mAP50(B)"),
    ("box_map50_95", "metrics/mAP50-95(B)"),
    ("mask_map50", "metrics/mAP50(M)"),
    ("mask_map50_95", "metrics/mAP50-95(M)"),
    ("mask_precision", "metrics/precision(M)"),
    ("mask_recall", "metrics/recall(M)"),
    ("train_seg_loss", "train/seg_loss"),
    ("val_seg_loss", "val/seg_loss"),
)


def _to_float(value: Any) -> float | None:
    """Convierte un valor escalar a ``float`` finito, o ``None`` si no es válido."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _to_json_scalar(value: Any) -> Any:
    """Normaliza un valor para serialización JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_to_json_scalar(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _to_json_scalar(v) for k, v in value.items()}
    return str(value)


def _delta(after: float | None, before: float | None) -> float | None:
    """Calcula ``after - before`` redondeado a 6 decimales."""
    if after is None or before is None:
        return None
    return round(after - before, 6)


def _clean_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Limpia espacios en las claves de una fila de métricas."""
    return {str(key).strip(): value for key, value in row.items()}


def _extract_epoch_metrics(cleaned_row: Mapping[str, Any], default_epoch: int) -> dict[str, Any]:
    """Extrae el resumen normalizado de métricas para una época."""
    raw_epoch = _to_float(cleaned_row.get("epoch"))
    epoch = int(round(raw_epoch)) if raw_epoch is not None else default_epoch
    metrics: dict[str, Any] = {"epoch": epoch}
    for target_key, source_key in _METRIC_COLUMN_MAP:
        metrics[target_key] = _to_float(cleaned_row.get(source_key))
    return metrics


def parse_results_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Parsea filas por época de Ultralytics y calcula evolución y mejor época.

    @param {Sequence[Mapping[str, Any]]} rows Filas de ``results.csv`` o ``train_results``.
    @returns {dict[str, Any]} Resumen con época inicial, mejor época, última época y deltas.
    """
    if not rows:
        return {
            "epochs_completed": 0,
            "best_epoch": None,
            "first_epoch_metrics": None,
            "best_epoch_metrics": None,
            "last_epoch_metrics": None,
            "evolution": None,
        }

    parsed_epochs = [
        _extract_epoch_metrics(_clean_row(row), index + 1) for index, row in enumerate(rows)
    ]
    first_metrics = parsed_epochs[0]
    last_metrics = parsed_epochs[-1]

    candidates = [item for item in parsed_epochs if item["mask_map50_95"] is not None]
    if candidates:
        best_metrics = max(candidates, key=lambda item: float(item["mask_map50_95"]))
    else:
        best_metrics = last_metrics

    evolution = {
        "mask_map50_95_gain": _delta(
            best_metrics["mask_map50_95"],
            first_metrics["mask_map50_95"],
        ),
        "mask_map50_gain": _delta(
            best_metrics["mask_map50"],
            first_metrics["mask_map50"],
        ),
        "box_map50_95_gain": _delta(
            best_metrics["box_map50_95"],
            first_metrics["box_map50_95"],
        ),
        "val_seg_loss_drop": _delta(
            first_metrics["val_seg_loss"],
            best_metrics["val_seg_loss"],
        ),
    }

    return {
        "epochs_completed": len(parsed_epochs),
        "best_epoch": best_metrics["epoch"],
        "first_epoch_metrics": first_metrics,
        "best_epoch_metrics": best_metrics,
        "last_epoch_metrics": last_metrics,
        "evolution": evolution,
    }


def parse_ultralytics_results_csv(csv_path: Path) -> dict[str, Any]:
    """Lee un ``results.csv`` de Ultralytics y resume la evolución por época."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return parse_results_table(rows)


def _train_results_to_rows(
    train_results: Any,
    fallback_csv: Path,
) -> list[dict[str, Any]]:
    """Convierte ``ckpt['train_results']`` o ``results.csv`` contiguo a filas por época."""
    if hasattr(train_results, "to_dict") and callable(train_results.to_dict):
        records = train_results.to_dict(orient="records")
        if isinstance(records, list):
            return [dict(row) for row in records if isinstance(row, Mapping)]

    if isinstance(train_results, Mapping):
        series: dict[str, Sequence[Any]] = {
            str(key): value
            for key, value in train_results.items()
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
        }
        if series:
            length = min(len(values) for values in series.values())
            return [
                {key: values[index] for key, values in series.items()}
                for index in range(length)
            ]

    if isinstance(train_results, Sequence) and not isinstance(
        train_results, (str, bytes, bytearray)
    ):
        return [dict(row) for row in train_results if isinstance(row, Mapping)]

    if fallback_csv.is_file():
        with fallback_csv.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    return []


def inspect_checkpoint_report(checkpoint_path: Path) -> dict[str, Any]:
    """Inspecciona un checkpoint PyTorch de Ultralytics y construye su reporte completo.

    @param {Path} checkpoint_path Ruta al archivo ``.pt``.
    @returns {dict[str, Any]} Metadatos, hiperparámetros, aumentaciones, métricas e historial.
    """
    checkpoint_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint_obj, Mapping):
        raise ValueError(f"Checkpoint inválido (no es un mapeo): {checkpoint_path}")

    raw_args = checkpoint_obj.get("train_args")
    train_args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}

    hyperparameters = {
        key: _to_json_scalar(train_args[key])
        for key in HYPERPARAMETER_KEYS
        if key in train_args
    }
    augmentation_config = {
        key: _to_json_scalar(train_args[key])
        for key in AUGMENTATION_KEYS
        if key in train_args
    }

    raw_metrics = checkpoint_obj.get("train_metrics")
    final_train_metrics: dict[str, Any] = {}
    if isinstance(raw_metrics, Mapping):
        for key, value in raw_metrics.items():
            cleaned_key = str(key).strip()
            numeric = _to_float(value)
            final_train_metrics[cleaned_key] = (
                numeric if numeric is not None else _to_json_scalar(value)
            )

    fallback_csv = checkpoint_path.parent.parent / "results.csv"
    rows = _train_results_to_rows(checkpoint_obj.get("train_results"), fallback_csv)
    epoch_history = parse_results_table(rows)

    return {
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "date": _to_json_scalar(checkpoint_obj.get("date")),
            "ultralytics_version": _to_json_scalar(checkpoint_obj.get("version")),
        },
        "training_hyperparameters": hyperparameters,
        "augmentation_config": augmentation_config,
        "final_train_metrics": final_train_metrics,
        "epoch_history": epoch_history,
    }


def _extract_comparison_metrics(payload: Mapping[str, Any]) -> dict[str, float | None]:
    """Extrae métricas comparables desde un reporte completo, historial o diccionario plano."""
    best_metrics: Mapping[str, Any] = {}
    epoch_history = payload.get("epoch_history")
    if isinstance(epoch_history, Mapping):
        candidate_best = epoch_history.get("best_epoch_metrics")
        if isinstance(candidate_best, Mapping):
            best_metrics = candidate_best
    elif isinstance(payload.get("best_epoch_metrics"), Mapping):
        best_metrics = payload["best_epoch_metrics"]

    raw_final = payload.get("final_train_metrics")
    final_metrics: Mapping[str, Any] = raw_final if isinstance(raw_final, Mapping) else {}
    normalized_final = _extract_epoch_metrics(_clean_row(final_metrics), default_epoch=0)

    direct_cleaned = _clean_row(payload)
    direct_normalized = _extract_epoch_metrics(direct_cleaned, default_epoch=0)

    resolved: dict[str, float | None] = {}
    for target_key, _ in _METRIC_COLUMN_MAP:
        value = _to_float(best_metrics.get(target_key))
        if value is None:
            value = _to_float(normalized_final.get(target_key))
        if value is None:
            value = _to_float(direct_cleaned.get(target_key))
        if value is None:
            value = _to_float(direct_normalized.get(target_key))
        resolved[target_key] = value
    return resolved


def compare_against_baseline(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Compara las mejores métricas de un candidato contra un baseline.

    @param {Mapping[str, Any]} candidate Reporte o métricas del run candidato.
    @param {Mapping[str, Any]} baseline Reporte o métricas del run baseline.
    @returns {dict[str, Any]} Deltas por métrica y bandera ``improved``.
    """
    cand = _extract_comparison_metrics(candidate)
    base = _extract_comparison_metrics(baseline)

    mask_map50_95_delta = _delta(cand["mask_map50_95"], base["mask_map50_95"])
    mask_map50_delta = _delta(cand["mask_map50"], base["mask_map50"])
    box_map50_95_delta = _delta(cand["box_map50_95"], base["box_map50_95"])
    mask_recall_delta = _delta(cand["mask_recall"], base["mask_recall"])
    mask_precision_delta = _delta(cand["mask_precision"], base["mask_precision"])

    if mask_map50_95_delta is not None:
        improved = mask_map50_95_delta > 0.0
    elif mask_map50_delta is not None:
        improved = mask_map50_delta > 0.0
    else:
        improved = False

    return {
        "mask_map50_95_delta": mask_map50_95_delta,
        "mask_map50_delta": mask_map50_delta,
        "box_map50_95_delta": box_map50_95_delta,
        "mask_recall_delta": mask_recall_delta,
        "mask_precision_delta": mask_precision_delta,
        "improved": improved,
    }


def _fmt_num(value: Any, decimals: int = 4) -> str:
    """Formatea números o valores nulos para tablas Markdown."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _format_single_run_markdown(report: Mapping[str, Any], heading_level: int = 1) -> list[str]:
    """Formatea un reporte individual de run en secciones Markdown."""
    lines: list[str] = []
    prefix = "#" * heading_level
    sub_prefix = "#" * (heading_level + 1)

    run_name = report.get("run_name")
    title = f"Run: {run_name}" if run_name else "Leaf Segmentation Run Report"
    lines.append(f"{prefix} {title}")
    lines.append("")

    checkpoint = report.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        lines.append(f"{sub_prefix} Checkpoint")
        lines.append("")
        lines.append(f"- **Path**: `{checkpoint.get('path', '—')}`")
        lines.append(f"- **SHA-256**: `{checkpoint.get('sha256', '—')}`")
        lines.append(f"- **Size (bytes)**: `{checkpoint.get('size_bytes', '—')}`")
        lines.append(f"- **Date**: `{checkpoint.get('date', '—')}`")
        lines.append(f"- **Ultralytics**: `{checkpoint.get('ultralytics_version', '—')}`")
        lines.append("")

    hyperparams = report.get("training_hyperparameters")
    if isinstance(hyperparams, Mapping) and hyperparams:
        lines.append(f"{sub_prefix} Training Hyperparameters")
        lines.append("")
        lines.append("| Parameter | Value |")
        lines.append("| --- | --- |")
        for key, value in hyperparams.items():
            lines.append(f"| `{key}` | `{value}` |")
        lines.append("")

    aug_config = report.get("augmentation_config")
    if isinstance(aug_config, Mapping) and aug_config:
        lines.append(f"{sub_prefix} Data Augmentation Config")
        lines.append("")
        lines.append("| Augmentation | Value |")
        lines.append("| --- | --- |")
        for key, value in aug_config.items():
            lines.append(f"| `{key}` | `{value}` |")
        lines.append("")

    epoch_history = report.get("epoch_history")
    if not isinstance(epoch_history, Mapping) and "best_epoch_metrics" in report:
        epoch_history = report

    if isinstance(epoch_history, Mapping):
        lines.append(f"{sub_prefix} Epoch Evolution")
        lines.append("")
        lines.append(
            f"- **Epochs completed**: {epoch_history.get('epochs_completed', 0)} "
            f"| **Best epoch**: {epoch_history.get('best_epoch', '—')}"
        )
        lines.append("")
        first_m = epoch_history.get("first_epoch_metrics")
        best_m = epoch_history.get("best_epoch_metrics")
        last_m = epoch_history.get("last_epoch_metrics")
        if any(isinstance(m, Mapping) for m in (first_m, best_m, last_m)):
            lines.append(
                "| Stage | Epoch | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | "
                "Mask P | Mask R | Train Seg Loss | Val Seg Loss |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for label, metrics in (("First", first_m), ("Best", best_m), ("Last", last_m)):
                if not isinstance(metrics, Mapping):
                    continue
                lines.append(
                    f"| {label} | {_fmt_num(metrics.get('epoch'))} | "
                    f"{_fmt_num(metrics.get('mask_map50_95'))} | "
                    f"{_fmt_num(metrics.get('mask_map50'))} | "
                    f"{_fmt_num(metrics.get('box_map50_95'))} | "
                    f"{_fmt_num(metrics.get('mask_precision'))} | "
                    f"{_fmt_num(metrics.get('mask_recall'))} | "
                    f"{_fmt_num(metrics.get('train_seg_loss'))} | "
                    f"{_fmt_num(metrics.get('val_seg_loss'))} |"
                )
            lines.append("")

        evolution = epoch_history.get("evolution")
        if isinstance(evolution, Mapping):
            lines.append(
                f"- **Gains (First -> Best)**: "
                f"mask_mAP50-95 `{_fmt_num(evolution.get('mask_map50_95_gain'))}`, "
                f"mask_mAP50 `{_fmt_num(evolution.get('mask_map50_gain'))}`, "
                f"box_mAP50-95 `{_fmt_num(evolution.get('box_map50_95_gain'))}`, "
                f"val_seg_loss_drop `{_fmt_num(evolution.get('val_seg_loss_drop'))}`"
            )
            lines.append("")

    comparison = report.get("baseline_comparison")
    if isinstance(comparison, Mapping):
        lines.append(f"{sub_prefix} Baseline Comparison")
        lines.append("")
        lines.append(
            "| Mask mAP50-95 Delta | Mask mAP50 Delta | Box mAP50-95 Delta | "
            "Mask Recall Delta | Mask Precision Delta | Improved |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        lines.append(
            f"| {_fmt_num(comparison.get('mask_map50_95_delta'))} | "
            f"{_fmt_num(comparison.get('mask_map50_delta'))} | "
            f"{_fmt_num(comparison.get('box_map50_95_delta'))} | "
            f"{_fmt_num(comparison.get('mask_recall_delta'))} | "
            f"{_fmt_num(comparison.get('mask_precision_delta'))} | "
            f"{_fmt_num(comparison.get('improved'))} |"
        )
        lines.append("")

    return lines


def format_run_report_markdown(report: Mapping[str, Any]) -> str:
    """Genera un reporte Markdown legible para un run o comparativa multi-run.

    @param {Mapping[str, Any]} report Reporte individual o consolidado.
    @returns {str} Documento Markdown formateado.
    """
    runs = report.get("runs")
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)):
        return "\n".join(_format_single_run_markdown(report, heading_level=1)).strip() + "\n"

    lines: list[str] = ["# Leaf Segmentation Run Evolution Report", ""]
    baseline_name = report.get("baseline_run")
    if baseline_name:
        lines.append(f"- **Baseline**: `{baseline_name}`")
    if report.get("generated_utc"):
        lines.append(f"- **Generated (UTC)**: `{report.get('generated_utc')}`")
    lines.append("")

    if runs:
        lines.append("## Run Comparison")
        lines.append("")
        lines.append(
            "| Run | Epochs | Best Epoch | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | "
            "Delta mAP50-95(M) | Improved |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for run in runs:
            if not isinstance(run, Mapping):
                continue
            history = run.get("epoch_history")
            hist_map = history if isinstance(history, Mapping) else {}
            best = hist_map.get("best_epoch_metrics")
            best_map = best if isinstance(best, Mapping) else {}
            comp = run.get("baseline_comparison")
            comp_map = comp if isinstance(comp, Mapping) else {}
            lines.append(
                f"| `{run.get('run_name', 'unknown')}` | "
                f"{_fmt_num(hist_map.get('epochs_completed'))} | "
                f"{_fmt_num(hist_map.get('best_epoch'))} | "
                f"{_fmt_num(best_map.get('mask_map50_95'))} | "
                f"{_fmt_num(best_map.get('mask_map50'))} | "
                f"{_fmt_num(best_map.get('box_map50_95'))} | "
                f"{_fmt_num(comp_map.get('mask_map50_95_delta'))} | "
                f"{_fmt_num(comp_map.get('improved'))} |"
            )
        lines.append("")

        for run in runs:
            if isinstance(run, Mapping):
                lines.extend(_format_single_run_markdown(run, heading_level=2))

    promoted = report.get("promoted_checkpoint")
    if isinstance(promoted, Mapping):
        lines.extend(_format_single_run_markdown(promoted, heading_level=2))

    return "\n".join(lines).strip() + "\n"


def write_text_atomic(path: Path, content: str) -> None:
    """Escribe texto UTF-8 de forma atómica (``fsync`` + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Escribe JSON de forma atómica (``fsync`` + ``os.replace``)."""
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    write_text_atomic(path, serialized)
