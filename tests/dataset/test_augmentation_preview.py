"""Unit tests for visual augmentation previews of YOLO-seg polygons."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.dataset.generate_augmentation_previews import main as cli_main
from src.data.augmentation_preview import (
    apply_horizontal_flip,
    apply_hsv_jitter,
    apply_rotation,
    apply_vertical_flip,
    generate_augmentation_preview_grid,
    generate_dataset_augmentation_previews,
)


def _sample_image_and_polygon() -> tuple[Image.Image, list[list[tuple[float, float]]]]:
    image = Image.new("RGB", (100, 80), (10, 20, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 16, 60, 48], fill=(30, 180, 50))
    polygons = [[(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]]
    return image, polygons


def test_apply_horizontal_flip_mirrors_image_and_x_coords() -> None:
    image, polygons = _sample_image_and_polygon()
    flipped_img, flipped_polys = apply_horizontal_flip(image, polygons)

    assert flipped_img.size == image.size
    assert len(flipped_polys) == 1
    expected = [(0.8, 0.2), (0.4, 0.2), (0.4, 0.6), (0.8, 0.6)]
    for (gx, gy), (ex, ey) in zip(flipped_polys[0], expected, strict=True):
        assert math.isclose(gx, ex, abs_tol=1e-6)
        assert math.isclose(gy, ey, abs_tol=1e-6)
    # Pixel at x=75 (was x=24 before flip) should be green
    assert flipped_img.getpixel((75, 25)) == (30, 180, 50)


def test_apply_vertical_flip_mirrors_image_and_y_coords() -> None:
    image, polygons = _sample_image_and_polygon()
    flipped_img, flipped_polys = apply_vertical_flip(image, polygons)

    assert flipped_img.size == image.size
    assert len(flipped_polys) == 1
    expected = [(0.2, 0.8), (0.6, 0.8), (0.6, 0.4), (0.2, 0.4)]
    for (gx, gy), (ex, ey) in zip(flipped_polys[0], expected, strict=True):
        assert math.isclose(gx, ex, abs_tol=1e-6)
        assert math.isclose(gy, ey, abs_tol=1e-6)
    # Pixel at y=55 (was y=24 before flip) should be green
    assert flipped_img.getpixel((30, 55)) == (30, 180, 50)


def test_apply_rotation_rotates_90_degrees_and_drops_degenerate_polygons() -> None:
    image = Image.new("RGB", (100, 100), (0, 0, 0))
    # Point at top-center (0.5, 0.1) rotates 90 deg CCW to left-center (0.1, 0.5)
    polygons = [
        [(0.5, 0.1), (0.6, 0.1), (0.55, 0.2)],
        [(0.1, 0.1), (0.2, 0.2)],  # < 3 points -> dropped
    ]
    rotated_img, rotated_polys = apply_rotation(image, polygons, 90.0)

    assert rotated_img.size == (100, 100)
    assert len(rotated_polys) == 1
    assert math.isclose(rotated_polys[0][0][0], 0.1, abs_tol=1e-5)
    assert math.isclose(rotated_polys[0][0][1], 0.5, abs_tol=1e-5)


def test_apply_hsv_jitter_preserves_polygons_and_is_deterministic() -> None:
    image, polygons = _sample_image_and_polygon()
    jittered_a, polys_a = apply_hsv_jitter(image, polygons, seed=42)
    jittered_b, polys_b = apply_hsv_jitter(image, polygons, seed=42)

    assert polys_a == polygons
    assert polys_b == polygons
    assert np.array_equal(np.asarray(jittered_a), np.asarray(jittered_b))
    assert not np.array_equal(np.asarray(jittered_a), np.asarray(image))


def test_generate_augmentation_preview_grid_writes_5_panel_png(tmp_path: Path) -> None:
    image, polygons = _sample_image_and_polygon()
    image_path = tmp_path / "sample.jpg"
    label_path = tmp_path / "sample.txt"
    output_path = tmp_path / "out" / "sample_grid.png"

    image.save(image_path)
    flat = " ".join(f"{x} {y}" for x, y in polygons[0])
    label_path.write_text(f"0 {flat}\n", encoding="utf-8")

    meta = generate_augmentation_preview_grid(image_path, label_path, output_path, seed=42)

    assert output_path.is_file()
    grid = Image.open(output_path)
    assert grid.width == image.width * 5
    assert grid.height > image.height
    assert meta["input_polygon_count"] == 1
    assert [p["label"] for p in meta["panels"]] == [
        "Original",
        "Flip LR",
        "Flip UD",
        "Rotación +20°",
        "HSV + Rotación -15°",
    ]


def test_generate_dataset_augmentation_previews_and_cli(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    (dataset_root / "images" / "train").mkdir(parents=True)
    (dataset_root / "labels" / "train").mkdir(parents=True)
    image, polygons = _sample_image_and_polygon()
    flat = " ".join(f"{x} {y}" for x, y in polygons[0])

    for idx in range(4):
        stem = f"img_{idx:02d}"
        image.save(dataset_root / "images" / "train" / f"{stem}.jpg")
        (dataset_root / "labels" / "train" / f"{stem}.txt").write_text(
            f"0 {flat}\n", encoding="utf-8"
        )

    output_dir = tmp_path / "previews"
    manifest = generate_dataset_augmentation_previews(
        dataset_root, output_dir, sample_count=2, seed=42
    )
    assert manifest["samples_generated"] == 2
    manifest_path = output_dir / "augmentation_preview_manifest.json"
    assert manifest_path.is_file()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(loaded["samples"]) == 2
    for sample in loaded["samples"]:
        assert Path(sample["output_path"]).is_file()

    cli_out = tmp_path / "cli_previews"
    cli_main(
        [
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(cli_out),
            "--sample-count",
            "3",
            "--seed",
            "7",
        ]
    )
    cli_manifest = json.loads(
        (cli_out / "augmentation_preview_manifest.json").read_text(encoding="utf-8")
    )
    assert cli_manifest["samples_generated"] == 3
    assert cli_manifest["seed"] == 7
