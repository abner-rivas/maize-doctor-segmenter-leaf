"""Paridad entre el checkpoint PyTorch y su versión exportada.

La comparación es por **instancia**, no por tensor: ambos modelos pasan por el mismo
adaptador (:class:`UltralyticsLeafSegmenter`) con los mismos umbrales, y se emparejan
sus máscaras por IoU. Así se mide lo que el pipeline consume de verdad (máscaras en
resolución original y confidences), incluido el efecto del postproceso.

Las funciones de comparación son puras y no requieren Ultralytics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from src.segmentation.leaf_segmenter import LeafInstance, LeafSegmenter

DEFAULT_MIN_MEAN_TOP_IOU = 0.95
DEFAULT_MIN_TOP_IOU = 0.80
DEFAULT_MIN_COUNT_AGREEMENT = 0.90
DEFAULT_MAX_CONFIDENCE_DIFF = 0.05
MIN_RELIABLE_SAMPLES = 20
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class SimpleInstance:
    """Instancia mínima comparable: máscara binaria y confidence."""

    mask: np.ndarray
    confidence: float


@dataclass(frozen=True)
class ImageParity:
    """Comparación de las instancias de una imagen."""

    image: str
    reference_count: int
    exported_count: int
    count_match: bool
    top_iou: float
    matched_ious: tuple[float, ...]
    max_confidence_diff: float
    unmatched_reference: int
    unmatched_exported: int


@dataclass
class ParitySummary:
    """Agregado de paridad sobre una muestra de imágenes."""

    format: str
    n_images: int
    count_agreement_rate: float
    mean_top_iou: float
    min_top_iou: float
    mean_matched_iou: float
    max_confidence_diff: float
    unmatched_reference: int
    unmatched_exported: int
    thresholds: dict[str, float]
    passed: bool
    warnings: list[str] = field(default_factory=list)
    worst_images: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    """IoU de dos máscaras binarias del mismo tamaño; dos vacías cuentan como 1.0."""
    if first.shape != second.shape:
        raise ValueError(f"Máscaras de distinto tamaño: {first.shape} != {second.shape}")
    a = first.astype(bool)
    b = second.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def to_simple(instances: Iterable[LeafInstance]) -> list[SimpleInstance]:
    """Convierte instancias del adaptador a máscaras booleanas."""
    return [
        SimpleInstance(mask=np.asarray(instance.mask.convert("L")) > 0,
                       confidence=float(instance.confidence))
        for instance in instances
    ]


def greedy_match(
    reference: Sequence[SimpleInstance],
    exported: Sequence[SimpleInstance],
    *,
    min_iou: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Empareja instancias por IoU descendente, uno a uno.

    @returns {list[tuple[int, int, float]]} Pares ``(i_ref, j_exp, iou)``.
    """
    candidates: list[tuple[float, int, int]] = []
    for i, ref in enumerate(reference):
        for j, exp in enumerate(exported):
            iou = mask_iou(ref.mask, exp.mask)
            if iou >= min_iou:
                candidates.append((iou, i, j))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_ref: set[int] = set()
    used_exp: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for iou, i, j in candidates:
        if i in used_ref or j in used_exp:
            continue
        used_ref.add(i)
        used_exp.add(j)
        pairs.append((i, j, iou))
    return pairs


def compare_instances(
    image: str,
    reference: Sequence[SimpleInstance],
    exported: Sequence[SimpleInstance],
) -> ImageParity:
    """Compara las instancias de una imagen entre ambos runtimes.

    ``top_iou`` compara la instancia de mayor confidence de cada lado: es la que más
    pesa en la selección de hoja. Si ambos lados están vacíos vale 1.0; si sólo uno lo
    está, 0.0.
    """
    if not reference and not exported:
        top_iou = 1.0
    elif not reference or not exported:
        top_iou = 0.0
    else:
        top_ref = max(reference, key=lambda item: item.confidence)
        top_exp = max(exported, key=lambda item: item.confidence)
        top_iou = mask_iou(top_ref.mask, top_exp.mask)
    pairs = greedy_match(reference, exported)
    confidence_diffs = [
        abs(reference[i].confidence - exported[j].confidence) for i, j, _ in pairs
    ]
    return ImageParity(
        image=image,
        reference_count=len(reference),
        exported_count=len(exported),
        count_match=len(reference) == len(exported),
        top_iou=top_iou,
        matched_ious=tuple(iou for _, _, iou in pairs),
        max_confidence_diff=max(confidence_diffs, default=0.0),
        unmatched_reference=len(reference) - len(pairs),
        unmatched_exported=len(exported) - len(pairs),
    )


def aggregate_parity(
    format_name: str,
    rows: Sequence[ImageParity],
    *,
    min_mean_top_iou: float = DEFAULT_MIN_MEAN_TOP_IOU,
    min_top_iou: float = DEFAULT_MIN_TOP_IOU,
    min_count_agreement: float = DEFAULT_MIN_COUNT_AGREEMENT,
    max_confidence_diff: float = DEFAULT_MAX_CONFIDENCE_DIFF,
) -> ParitySummary:
    """Agrega la paridad por imagen y decide si el exportado es equivalente."""
    if not rows:
        raise ValueError("La paridad requiere al menos una imagen")
    top_ious = [row.top_iou for row in rows]
    matched = [iou for row in rows for iou in row.matched_ious]
    summary = ParitySummary(
        format=format_name,
        n_images=len(rows),
        count_agreement_rate=sum(row.count_match for row in rows) / len(rows),
        mean_top_iou=float(np.mean(top_ious)),
        min_top_iou=float(np.min(top_ious)),
        mean_matched_iou=float(np.mean(matched)) if matched else 1.0,
        max_confidence_diff=max(row.max_confidence_diff for row in rows),
        unmatched_reference=sum(row.unmatched_reference for row in rows),
        unmatched_exported=sum(row.unmatched_exported for row in rows),
        thresholds={
            "min_mean_top_iou": min_mean_top_iou,
            "min_top_iou": min_top_iou,
            "min_count_agreement": min_count_agreement,
            "max_confidence_diff": max_confidence_diff,
        },
        passed=False,
    )
    summary.passed = (
        summary.mean_top_iou >= min_mean_top_iou
        and summary.min_top_iou >= min_top_iou
        and summary.count_agreement_rate >= min_count_agreement
        and summary.max_confidence_diff <= max_confidence_diff
    )
    if len(rows) < MIN_RELIABLE_SAMPLES:
        summary.warnings.append(
            f"Muestra pequeña ({len(rows)} < {MIN_RELIABLE_SAMPLES}): paridad poco fiable"
        )
    worst = sorted(rows, key=lambda row: (row.top_iou, -row.max_confidence_diff))[:5]
    summary.worst_images = [
        {
            "image": row.image,
            "top_iou": row.top_iou,
            "reference_count": row.reference_count,
            "exported_count": row.exported_count,
            "max_confidence_diff": row.max_confidence_diff,
        }
        for row in worst
    ]
    return summary


def sample_split_images(dataset_root: Path, split: str, sample_size: int) -> list[Path]:
    """Primeras ``sample_size`` imágenes (orden lexicográfico) de un split."""
    if sample_size <= 0:
        raise ValueError("sample_size debe ser positivo")
    directory = dataset_root / "images" / split
    if not directory.is_dir():
        raise FileNotFoundError(f"No existe el split {split!r}: {directory}")
    images = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"El split {split!r} no contiene imágenes")
    return images[:sample_size]


def run_parity(
    format_name: str,
    reference: LeafSegmenter,
    exported: LeafSegmenter,
    images: Sequence[Path],
    **thresholds: float,
) -> ParitySummary:
    """Ejecuta ambos segmentadores sobre las imágenes y agrega la paridad."""
    rows: list[ImageParity] = []
    for path in images:
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        rows.append(
            compare_instances(
                path.name,
                to_simple(reference.segment(image)),
                to_simple(exported.segment(image)),
            )
        )
    return aggregate_parity(format_name, rows, **thresholds)
