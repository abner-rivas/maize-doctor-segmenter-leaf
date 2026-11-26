"""Visual augmentation preview generator for YOLO-seg leaf polygons."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Polygon = list[tuple[float, float]]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clean_polygon(points: Sequence[tuple[float, float]]) -> Polygon:
    """Clamp coordinates to [0, 1] and drop consecutive duplicates."""
    cleaned: Polygon = []
    for raw_x, raw_y in points:
        x = _clamp01(raw_x)
        y = _clamp01(raw_y)
        if not cleaned or (abs(x - cleaned[-1][0]) > 1e-6 or abs(y - cleaned[-1][1]) > 1e-6):
            cleaned.append((x, y))
    if len(cleaned) >= 2 and (
        abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-6
        and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-6
    ):
        cleaned.pop()
    return cleaned


def parse_yolo_seg_labels(label_path: Path) -> list[Polygon]:
    """Parse normalized YOLO-seg polygons from a label file."""
    if not label_path.is_file():
        return []
    polygons: list[Polygon] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = raw_line.strip().split()
        if len(tokens) < 7:
            continue
        coords = [float(token) for token in tokens[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        points = [(_clamp01(coords[i]), _clamp01(coords[i + 1])) for i in range(0, len(coords), 2)]
        cleaned = _clean_polygon(points)
        if len(cleaned) >= 3:
            polygons.append(cleaned)
    return polygons


def apply_horizontal_flip(
    image: Image.Image,
    polygons: Sequence[Sequence[tuple[float, float]]],
) -> tuple[Image.Image, list[Polygon]]:
    """Flip image horizontally and mirror polygon x-coordinates (x' = 1.0 - x)."""
    rgb = image.convert("RGB")
    flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    transformed: list[Polygon] = []
    for poly in polygons:
        pts = [(_clamp01(1.0 - x), _clamp01(y)) for x, y in poly]
        cleaned = _clean_polygon(pts)
        if len(cleaned) >= 3:
            transformed.append(cleaned)
    return flipped, transformed


def apply_vertical_flip(
    image: Image.Image,
    polygons: Sequence[Sequence[tuple[float, float]]],
) -> tuple[Image.Image, list[Polygon]]:
    """Flip image vertically and mirror polygon y-coordinates (y' = 1.0 - y)."""
    rgb = image.convert("RGB")
    flipped = rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    transformed: list[Polygon] = []
    for poly in polygons:
        pts = [(_clamp01(x), _clamp01(1.0 - y)) for x, y in poly]
        cleaned = _clean_polygon(pts)
        if len(cleaned) >= 3:
            transformed.append(cleaned)
    return flipped, transformed


def apply_rotation(
    image: Image.Image,
    polygons: Sequence[Sequence[tuple[float, float]]],
    degrees: float,
) -> tuple[Image.Image, list[Polygon]]:
    """Rotate image around its center and apply the same 2D pixel rotation to polygons."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    rotated = rgb.rotate(
        degrees,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(0, 0, 0),
    )
    if width <= 0 or height <= 0:
        return rotated, []

    theta = math.radians(degrees)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cx = width / 2.0
    cy = height / 2.0

    transformed: list[Polygon] = []
    for poly in polygons:
        pts: Polygon = []
        for nx, ny in poly:
            dx = nx * width - cx
            dy = ny * height - cy
            # Screen-space CCW rotation matching PIL.Image.rotate(degrees)
            rx = cx + (dx * cos_t + dy * sin_t)
            ry = cy + (-dx * sin_t + dy * cos_t)
            pts.append((_clamp01(rx / width), _clamp01(ry / height)))
        cleaned = _clean_polygon(pts)
        if len(cleaned) >= 3:
            transformed.append(cleaned)
    return rotated, transformed


def apply_hsv_jitter(
    image: Image.Image,
    polygons: Sequence[Sequence[tuple[float, float]]],
    *,
    h_gain: float = 0.015,
    s_gain: float = 0.3,
    v_gain: float = 0.2,
    seed: int = 42,
) -> tuple[Image.Image, list[Polygon]]:
    """Adjust image HSV channels deterministically while keeping polygons intact."""
    rgb = image.convert("RGB")
    rng = np.random.default_rng(seed)
    dh = float(rng.uniform(-h_gain, h_gain)) * 255.0
    ds = 1.0 + float(rng.uniform(-s_gain, s_gain))
    dv = 1.0 + float(rng.uniform(-v_gain, v_gain))

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32).copy()
    hsv[..., 0] = (hsv[..., 0] + dh) % 256.0
    hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0.0, 255.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * dv, 0.0, 255.0)
    jittered = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")

    preserved: list[Polygon] = [[(float(x), float(y)) for x, y in poly] for poly in polygons]
    return jittered, preserved


def render_polygon_overlay(
    image: Image.Image,
    polygons: Sequence[Sequence[tuple[float, float]]],
) -> Image.Image:
    """Draw semi-transparent green fill and outline for normalized polygons."""
    base = image.convert("RGBA")
    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    for poly in polygons:
        if len(poly) < 3:
            continue
        pixel_pts = [(x * width, y * height) for x, y in poly]
        draw.polygon(
            pixel_pts,
            fill=(34, 197, 94, 80),
            outline=(22, 163, 74, 235),
            width=2,
        )

    return Image.alpha_composite(base, overlay).convert("RGB")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _save_png_atomic(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def generate_augmentation_preview_grid(
    image_path: Path,
    label_path: Path,
    output_path: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a 5-panel horizontal PNG strip showing polygon-aligned augmentations."""
    image = Image.open(image_path).convert("RGB")
    polygons = parse_yolo_seg_labels(label_path)

    hsv_img, hsv_polys = apply_hsv_jitter(image, polygons, seed=seed)
    panels_data: list[tuple[str, Image.Image, list[Polygon]]] = [
        ("Original", image, [[(float(x), float(y)) for x, y in p] for p in polygons]),
        ("Flip LR", *apply_horizontal_flip(image, polygons)),
        ("Flip UD", *apply_vertical_flip(image, polygons)),
        ("Rotación +20°", *apply_rotation(image, polygons, 20.0)),
        ("HSV + Rotación -15°", *apply_rotation(hsv_img, hsv_polys, -15.0)),
    ]

    panel_w, panel_h = image.size
    header_h = 26
    canvas = Image.new("RGB", (panel_w * len(panels_data), panel_h + header_h), (24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    panel_meta: list[dict[str, Any]] = []
    for idx, (title, aug_img, aug_polys) in enumerate(panels_data):
        x_offset = idx * panel_w
        rendered = render_polygon_overlay(aug_img, aug_polys)
        canvas.paste(rendered, (x_offset, header_h))
        draw.text((x_offset + 8, 6), title, fill=(244, 244, 245), font=font)
        panel_meta.append({"label": title, "polygon_count": len(aug_polys)})

    _save_png_atomic(canvas, output_path)
    return {
        "image_path": str(image_path),
        "label_path": str(label_path),
        "output_path": str(output_path),
        "input_polygon_count": len(polygons),
        "panels": panel_meta,
    }


def generate_dataset_augmentation_previews(
    dataset_root: Path,
    output_dir: Path,
    *,
    sample_count: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate augmentation preview grids for the first sample_count train images."""
    train_images_dir = dataset_root / "images" / "train"
    train_labels_dir = dataset_root / "labels" / "train"
    if not train_images_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de imágenes train: {train_images_dir}")

    image_paths = sorted(
        path
        for path in train_images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )[: max(0, sample_count)]

    output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for idx, image_path in enumerate(image_paths):
        label_path = train_labels_dir / f"{image_path.stem}.txt"
        output_path = output_dir / f"{image_path.stem}_aug_preview.png"
        entry = generate_augmentation_preview_grid(
            image_path,
            label_path,
            output_path,
            seed=seed + idx,
        )
        samples.append(entry)

    manifest: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "sample_count_requested": sample_count,
        "samples_generated": len(samples),
        "seed": seed,
        "samples": samples,
    }
    _write_json_atomic(output_dir / "augmentation_preview_manifest.json", manifest)
    return manifest
