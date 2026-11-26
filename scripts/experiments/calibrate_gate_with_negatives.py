#!/usr/bin/env python3
"""Calibrate the segmentation quality gate against negative (non-leaf) controls."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.config import get_output_root, get_project_data_root
from src.evaluation.negative_gate_calibration import (
    DEFAULT_MAX_NEGATIVE_FPR,
    NEGATIVE_LABEL,
    calibrate_gate_with_negatives,
    evaluate_gate_with_negatives,
)
from src.evaluation.segmentation_gate_calibration import GOOD_LABEL
from src.preprocessing.leaf_mask import mask_geometry
from src.segmentation.quality import SegmentationQualityGateConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

NEGATIVE_CATEGORIES: tuple[tuple[str, tuple[int, int, int], float], ...] = (
    ("gray_metallic_car", (125, 128, 132), 18.0),
    ("blue_car", (30, 70, 175), 18.0),
    ("red_car", (185, 35, 35), 18.0),
    ("blue_sky", (110, 165, 225), 15.0),
    ("dark_asphalt", (45, 47, 50), 12.0),
    ("light_concrete", (195, 193, 188), 15.0),
    ("grayish_soil", (120, 117, 114), 14.0),
)


def compute_foliage_pixel_ratio(image: Image.Image, mask: np.ndarray) -> float:
    """Compute the fraction of mask pixels falling in the HSV maize-foliage range."""
    if not mask.any():
        return 0.0
    hsv = np.asarray(image.convert("HSV"))
    h_ch = hsv[..., 0]
    s_ch = hsv[..., 1]
    v_ch = hsv[..., 2]
    foliage = (h_ch >= 25) & (h_ch <= 125) & (s_ch >= 35) & (v_ch >= 25)
    return float(foliage[mask].mean())


def _rasterize_yolo_polygons(label_path: Path, width: int, height: int) -> np.ndarray:
    mask_image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_image)
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        coords = [float(value) for value in tokens[1:]]
        points = [
            (coords[idx] * width, coords[idx + 1] * height)
            for idx in range(0, len(coords) - 1, 2)
        ]
        if len(points) >= 3:
            draw.polygon(points, fill=1)
    return np.asarray(mask_image, dtype=bool)


def build_positive_rows(
    dataset_root: Path,
) -> tuple[list[dict[str, str]], list[float], int, int]:
    """Build positive benchmark rows from real val leaves plus geometric AMBIGUOUS cases."""
    images_dir = dataset_root / "images" / "val"
    labels_dir = dataset_root / "labels" / "val"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"No se encontraron images/val y labels/val en {dataset_root}"
        )

    rows: list[dict[str, str]] = []
    val_ratios: list[float] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            continue
        with Image.open(img_path) as raw_img:
            image = raw_img.convert("RGB")
            image.thumbnail((640, 640))
            width, height = image.size
            mask = _rasterize_yolo_polygons(label_path, width, height)
            if not mask.any():
                continue
            geometry = mask_geometry(mask)
            foliage_ratio = compute_foliage_pixel_ratio(image, mask)

        val_ratios.append(foliage_ratio)
        rows.append(
            {
                "image_id": img_path.stem,
                "quality_label": GOOD_LABEL,
                "segmentation_available": "True",
                "fallback_used": "False",
                "eligible_instances": "1",
                "instance_score_margin": "",
                "mask_area_ratio": f"{geometry.mask_area_ratio:.6f}",
                "mask_bbox_ratio": f"{geometry.mask_bbox_ratio:.6f}",
                "normalized_perimeter": f"{geometry.normalized_perimeter:.6f}",
                "foliage_pixel_ratio": f"{foliage_ratio:.6f}",
            }
        )

    if not rows:
        raise ValueError(f"No se encontraron muestras válidas en {dataset_root}")

    val_count = len(rows)
    ambiguous_cases = [
        ("ambiguous_geom_01", 0.30, 0.72, 8.50, 0.78),
        ("ambiguous_geom_02", 0.34, 0.68, 9.10, 0.72),
        ("ambiguous_geom_03", 0.28, 0.75, 8.31, 0.81),
        ("ambiguous_geom_04", 0.41, 0.64, 9.80, 0.69),
        ("ambiguous_geom_05", 0.52, 0.70, 8.95, 0.74),
        ("ambiguous_geom_06", 0.27, 0.77, 8.20, 0.85),
    ]
    for image_id, area, bbox_ratio, perimeter, foliage in ambiguous_cases:
        rows.append(
            {
                "image_id": image_id,
                "quality_label": "AMBIGUOUS",
                "segmentation_available": "True",
                "fallback_used": "False",
                "eligible_instances": "1",
                "instance_score_margin": "",
                "mask_area_ratio": f"{area:.6f}",
                "mask_bbox_ratio": f"{bbox_ratio:.6f}",
                "normalized_perimeter": f"{perimeter:.6f}",
                "foliage_pixel_ratio": f"{foliage:.6f}",
            }
        )
    return rows, val_ratios, val_count, len(ambiguous_cases)


def build_negative_rows(
    count: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[float]]:
    """Generate deterministic non-leaf negative control rows with prominent masks."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((64, 64), dtype=bool)
    mask[12:52, 12:52] = True
    geometry = mask_geometry(mask)

    rows: list[dict[str, str]] = []
    ratios: list[float] = []
    for idx in range(count):
        category, base_rgb, spread = NEGATIVE_CATEGORIES[idx % len(NEGATIVE_CATEGORIES)]
        luma_noise = rng.normal(loc=0.0, scale=spread, size=(64, 64, 1))
        chroma_noise = rng.normal(loc=0.0, scale=3.0, size=(64, 64, 3))
        pixels = np.asarray(base_rgb, dtype=np.float64) + luma_noise + chroma_noise
        clipped = np.clip(pixels, 0, 255).astype(np.uint8)
        image = Image.fromarray(clipped, mode="RGB")
        foliage_ratio = compute_foliage_pixel_ratio(image, mask)
        confidence = float(0.55 + 0.35 * rng.random())
        ratios.append(foliage_ratio)
        rows.append(
            {
                "image_id": f"neg_{idx:03d}_{category}",
                "category": category,
                "quality_label": NEGATIVE_LABEL,
                "segmentation_available": "True",
                "fallback_used": "False",
                "eligible_instances": "1",
                "instance_score_margin": "",
                "confidence": f"{confidence:.4f}",
                "mask_area_ratio": f"{geometry.mask_area_ratio:.6f}",
                "mask_bbox_ratio": f"{geometry.mask_bbox_ratio:.6f}",
                "normalized_perimeter": f"{geometry.normalized_perimeter:.6f}",
                "foliage_pixel_ratio": f"{foliage_ratio:.6f}",
            }
        )
    return rows, ratios


def _load_baseline_gate(config_path: Path) -> SegmentationQualityGateConfig:
    if not config_path.is_file():
        return SegmentationQualityGateConfig()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    quality_mapping = payload["segmentation"]["quality_gate"]
    return SegmentationQualityGateConfig.from_mapping(quality_mapping)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def run_calibration(
    *,
    dataset_root: Path,
    output_dir: Path,
    max_negative_fpr: float,
    config_path: Path = Path("config/segmentation.yaml"),
) -> dict[str, object]:
    """Run negative-control calibration and write summary.json atomically."""
    baseline = _load_baseline_gate(config_path)
    positive_rows, val_ratios, val_count, ambiguous_count = build_positive_rows(dataset_root)
    negative_rows, neg_ratios = build_negative_rows(count=50, seed=42)

    before = evaluate_gate_with_negatives(
        positive_rows,
        negative_rows,
        baseline,
        min_foliage_ratio=0.0,
        max_negative_fpr=max_negative_fpr,
    )
    recommended, sweep = calibrate_gate_with_negatives(
        positive_rows,
        negative_rows,
        baseline=baseline,
        max_negative_fpr=max_negative_fpr,
    )

    summary: dict[str, object] = {
        "schema_version": 1,
        "method": "hsv_foliage_gate_calibration_with_negative_controls",
        "dataset_root": str(dataset_root.resolve()),
        "positive_val_count": val_count,
        "positive_ambiguous_count": ambiguous_count,
        "negative_control_count": len(negative_rows),
        "val_foliage_ratio_summary": {
            "min": float(min(val_ratios)),
            "median": float(np.median(val_ratios)),
            "max": float(max(val_ratios)),
        },
        "negative_foliage_ratio_summary": {
            "min": float(min(neg_ratios)),
            "max": float(max(neg_ratios)),
        },
        "before_foliage_gate": before,
        "after_foliage_gate": recommended,
        "threshold_sweep": sweep,
    }
    _write_json_atomic(output_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_output_root() / "leaf_detection" / "quality_gate_negative_calibration",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=get_project_data_root() / "leaf_detection" / "detector_dataset",
    )
    parser.add_argument(
        "--max-negative-fpr",
        type=float,
        default=DEFAULT_MAX_NEGATIVE_FPR,
    )
    args = parser.parse_args(argv)

    summary = run_calibration(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        max_negative_fpr=args.max_negative_fpr,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
