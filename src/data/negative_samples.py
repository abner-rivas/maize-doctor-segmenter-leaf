"""Prepare background/negative images with empty YOLO-seg labels."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "filename",
    "sha256",
    "width",
    "height",
    "image_path",
    "label_path",
)


class NegativeSampleError(RuntimeError):
    """Raised when negative sample inputs are invalid or leak dataset splits."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_csv_hashes(csv_path: Path) -> set[str]:
    hashes: set[str] = set()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = (row.get("image_sha256") or row.get("sha256") or "").strip()
            if value:
                hashes.add(value)
    return hashes


def _collect_forbidden_hashes(dataset_root: Path | None) -> set[str]:
    if dataset_root is None:
        return set()
    forbidden: set[str] = set()
    split_manifest = dataset_root / "manifests" / "split_manifest.csv"
    if split_manifest.is_file():
        forbidden.update(_load_csv_hashes(split_manifest))

    pilot_dir = dataset_root.parent / "pilot"
    if pilot_dir.is_dir():
        for csv_path in sorted(pilot_dir.rglob("*.csv")):
            forbidden.update(_load_csv_hashes(csv_path))
        for file_path in sorted(pilot_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                forbidden.add(_sha256(file_path))
    return forbidden


def _validate_and_load_rgb(image_path: Path) -> tuple[int, int, str]:
    try:
        with Image.open(image_path) as image:
            image.load()
            mode = image.mode
            width, height = image.size
    except Exception as exc:
        raise NegativeSampleError(f"Imagen negativa inválida {image_path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise NegativeSampleError(f"Dimensiones inválidas en {image_path}: {width}x{height}")
    return width, height, mode


def _materialize_jpeg(source_path: Path, dest_path: Path, *, mode: str) -> None:
    if source_path.suffix.lower() in {".jpg", ".jpeg"} and mode == "RGB":
        shutil.copy2(source_path, dest_path)
        return
    with Image.open(source_path) as image:
        image.convert("RGB").save(dest_path, format="JPEG", quality=95)


def prepare_negative_samples(
    source_dir: Path,
    output_dir: Path,
    *,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate, and materialize negative images with empty YOLO-seg labels."""
    if not source_dir.is_dir():
        raise NegativeSampleError(f"El directorio fuente no existe: {source_dir}")

    candidates = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not candidates:
        raise NegativeSampleError(f"No se encontraron imágenes en {source_dir}")

    forbidden_hashes = _collect_forbidden_hashes(dataset_root)
    images_dir = output_dir / "images" / "train"
    labels_dir = output_dir / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    used_stems: set[str] = set()
    duplicates_skipped = 0
    rows: list[dict[str, str | int]] = []

    for src_path in candidates:
        file_sha = _sha256(src_path)
        width, height, mode = _validate_and_load_rgb(src_path)

        if file_sha in forbidden_hashes:
            raise NegativeSampleError(
                f"Colisión de SHA-256 con dataset/piloto para {src_path.name}: {file_sha}"
            )
        if file_sha in seen_hashes:
            duplicates_skipped += 1
            continue
        seen_hashes.add(file_sha)

        stem = src_path.stem
        if stem in used_stems:
            stem = f"{stem}_{file_sha[:8]}"
        used_stems.add(stem)

        dest_img = images_dir / f"{stem}.jpg"
        dest_lbl = labels_dir / f"{stem}.txt"
        _materialize_jpeg(src_path, dest_img, mode=mode)
        dest_lbl.write_text("", encoding="utf-8")

        rows.append(
            {
                "image_id": f"neg_{file_sha[:16]}",
                "filename": dest_img.name,
                "sha256": file_sha,
                "width": width,
                "height": height,
                "image_path": f"images/train/{dest_img.name}",
                "label_path": f"labels/train/{dest_lbl.name}",
            }
        )

    manifest_path = output_dir / "negative_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    lock_payload: dict[str, Any] = {
        "negative_count": len(rows),
        "duplicates_skipped": duplicates_skipped,
        "manifest_sha256": _sha256(manifest_path),
        "hashes": [str(row["sha256"]) for row in rows],
        "manifest_path": str(manifest_path.resolve()),
    }
    lock_path = output_dir / "negative_lock.json"
    lock_path.write_text(
        json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return lock_payload
