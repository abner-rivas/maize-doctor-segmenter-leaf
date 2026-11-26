"""Métricas reales del modelo exportado sobre un split completo.

La paridad (:mod:`src.export.segmenter_parity`) compara contra PyTorch sobre una
muestra; aquí se corre el split entero con el validador de Ultralytics y se reporta la
caída real de mAP de máscara y de caja. Importa sobre todo con FP16/INT8, que pueden
aprobar una paridad laxa y aun así perder recall.

``test`` es de un solo uso en este proyecto: evaluarlo exige confirmación explícita.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_MAX_MASK_MAP_DROP = 0.01
ALLOWED_SPLITS = ("val", "test")


class ExportEvaluationError(RuntimeError):
    """Se lanza cuando la evaluación del exportado no es válida."""


@dataclass
class SplitMetrics:
    """Métricas de un modelo sobre un split."""

    model_path: str
    box_map50: float
    box_map50_95: float
    mask_map50: float
    mask_map50_95: float


@dataclass
class ExportEvaluation:
    """Comparación de métricas PyTorch vs. exportado sobre un split."""

    format: str
    split: str
    reference: SplitMetrics
    exported: SplitMetrics
    mask_map50_95_drop: float
    box_map50_95_drop: float
    max_mask_map_drop: float
    passed: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def require_split(split: str, *, confirm_test: bool) -> str:
    """Valida el split pedido y protege el test retenido."""
    if split not in ALLOWED_SPLITS:
        raise ExportEvaluationError(f"Split no permitido: {split!r}; use {ALLOWED_SPLITS}")
    if split == "test" and not confirm_test:
        raise ExportEvaluationError(
            "test es de un solo uso: evaluar el exportado sobre test exige "
            "--confirm-test true (CONFIRM_EXPORT_TEST_EVALUATION=1 en make)"
        )
    return split


def metrics_from_ultralytics(model_path: str, metrics: Any) -> SplitMetrics:
    """Extrae mAP de caja y máscara del objeto ``SegmentMetrics`` de Ultralytics."""
    try:
        return SplitMetrics(
            model_path=model_path,
            box_map50=float(metrics.box.map50),
            box_map50_95=float(metrics.box.map),
            mask_map50=float(metrics.seg.map50),
            mask_map50_95=float(metrics.seg.map),
        )
    except AttributeError as exc:
        raise ExportEvaluationError(f"Métricas Ultralytics incompletas: {exc}") from exc


def compare_metrics(
    format_name: str,
    split: str,
    reference: SplitMetrics,
    exported: SplitMetrics,
    *,
    max_mask_map_drop: float = DEFAULT_MAX_MASK_MAP_DROP,
) -> ExportEvaluation:
    """Calcula la caída de métricas y decide si el exportado es aceptable."""
    mask_drop = reference.mask_map50_95 - exported.mask_map50_95
    box_drop = reference.box_map50_95 - exported.box_map50_95
    evaluation = ExportEvaluation(
        format=format_name,
        split=split,
        reference=reference,
        exported=exported,
        mask_map50_95_drop=mask_drop,
        box_map50_95_drop=box_drop,
        max_mask_map_drop=max_mask_map_drop,
        passed=mask_drop <= max_mask_map_drop,
    )
    if box_drop > max_mask_map_drop:
        evaluation.warnings.append(
            f"mAP50-95 de caja cae {box_drop:.4f} (> {max_mask_map_drop})"
        )
    return evaluation


def validate_model(
    model_path: Path,
    dataset_yaml: Path,
    split: str,
    *,
    image_size: int,
    device: str,
    project: Path,
    name: str,
    yolo_factory: Callable[..., Any] | None = None,
) -> SplitMetrics:
    """Corre ``YOLO.val`` sobre un split y devuelve sus métricas.

    ``batch=1`` porque el exportado tiene forma de entrada estática.
    """
    if yolo_factory is None:
        from ultralytics import YOLO  # pyright: ignore[reportMissingImports]

        yolo_factory = YOLO
    model = yolo_factory(str(model_path), task="segment")
    metrics = model.val(
        data=str(dataset_yaml),
        split=split,
        imgsz=image_size,
        batch=1,
        device=device,
        project=str(project),
        name=name,
        exist_ok=True,
        plots=False,
        save_json=False,
        verbose=False,
    )
    return metrics_from_ultralytics(str(model_path), metrics)
