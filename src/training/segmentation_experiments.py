"""Deterministic inputs for segmentation ablations."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import yaml


class ExperimentInputError(RuntimeError):
    """Raised when an experiment input would be incomplete or leak another split."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _max_polygon_area_ratio(label_path: Path) -> float:
    if not label_path.is_file():
        return 0.0
    max_area = 0.0
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 7 or len(parts) % 2 == 0:
            continue
        try:
            coords = [(float(parts[i]), float(parts[i + 1])) for i in range(1, len(parts), 2)]
        except ValueError:
            continue
        shifted = coords[1:] + coords[:1]
        area = 0.5 * abs(
            sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(coords, shifted, strict=True))
        )
        if area > max_area:
            max_area = area
    return max_area


def materialize_source_balanced_dataset(
    dataset_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Oversample each training source to the largest source count.

    Validation remains the original frozen validation directory. Test is
    deliberately omitted from the generated YAML so training cannot read it.
    """
    manifest_path = dataset_root / "manifests" / "split_manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        train_rows = [row for row in csv.DictReader(handle) if row.get("split") == "train"]
    if not train_rows:
        raise ExperimentInputError("No hay filas train en split_manifest.csv")
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in train_rows:
        by_source[row["source_dataset"]].append(row)
    if len(by_source) < 2:
        raise ExperimentInputError("Se requieren al menos dos fuentes para balancear")
    for rows in by_source.values():
        rows.sort(key=lambda row: row["filename"])

    target = max(len(rows) for rows in by_source.values())
    sources = sorted(by_source)
    balanced: list[dict[str, str]] = []
    for index in range(target):
        for source in sources:
            rows = by_source[source]
            balanced.append(rows[index % len(rows)])

    image_paths = [(dataset_root / row["materialized_image_path"]).resolve() for row in balanced]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise ExperimentInputError(f"Faltan imágenes train: {missing[:3]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_list = output_dir / "train_source_balanced.txt"
    train_list.write_text(
        "".join(f"{path}\n" for path in image_paths),
        encoding="utf-8",
    )
    dataset_yaml = output_dir / "dataset_source_balanced.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root.resolve()),
                "train": str(train_list.resolve()),
                "val": str((dataset_root / "images" / "val").resolve()),
                "names": {0: "maize_leaf"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    input_counts = {source: len(rows) for source, rows in sorted(by_source.items())}
    output_counts = {source: target for source in sources}
    return {
        "profile": "source_balanced_corn",
        "input_train_images": len(train_rows),
        "output_train_entries": len(balanced),
        "input_source_counts": input_counts,
        "output_source_counts": output_counts,
        "duplicates_added": len(balanced) - len(train_rows),
        "train_list": str(train_list.resolve()),
        "train_list_sha256": _sha256(train_list),
        "dataset_yaml": str(dataset_yaml.resolve()),
        "dataset_yaml_sha256": _sha256(dataset_yaml),
        "validation_split": str((dataset_root / "images" / "val").resolve()),
        "test_included": False,
        "pilot_included": False,
    }


def materialize_hard_negative_balanced_dataset(
    dataset_root: Path,
    output_dir: Path,
    *,
    negatives_dir: Path | None = None,
    max_full_frame_area_ratio: float = 0.95,
) -> dict[str, object]:
    """Combine canonical train images with validated empty-label negative samples.

    Classifies canonical train images into full-frame vs visible-background
    using normalized polygon area, verifies negative labels are 0-byte ``.txt``
    files, and omits test and pilot splits from the generated dataset YAML.
    """
    manifest_path = dataset_root / "manifests" / "split_manifest.csv"
    if not manifest_path.is_file():
        raise ExperimentInputError(f"Falta split_manifest.csv en {manifest_path}")
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        train_rows = [row for row in csv.DictReader(handle) if row.get("split") == "train"]
    if not train_rows:
        raise ExperimentInputError("No hay filas train en split_manifest.csv")
    train_rows.sort(key=lambda row: row["filename"])

    train_image_paths: list[Path] = []
    full_frame_count = 0
    for row in train_rows:
        img_path = (dataset_root / row["materialized_image_path"]).resolve()
        if not img_path.is_file():
            raise ExperimentInputError(f"Falta imagen train: {img_path}")
        train_image_paths.append(img_path)

        rel_label = row.get("materialized_label_path") or (
            f"labels/train/{Path(row['filename']).stem}.txt"
        )
        area_ratio = _max_polygon_area_ratio(dataset_root / rel_label)
        if area_ratio >= max_full_frame_area_ratio:
            full_frame_count += 1

    resolved_negatives = (
        negatives_dir if negatives_dir is not None else dataset_root.parent / "negative_samples"
    )
    negative_paths: list[Path] = []
    neg_images_dir = resolved_negatives / "images" / "train"
    if resolved_negatives.is_dir() and neg_images_dir.is_dir():
        image_suffixes = {".jpg", ".jpeg", ".png"}
        for neg_img in sorted(
            path
            for path in neg_images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in image_suffixes
        ):
            neg_lbl = resolved_negatives / "labels" / "train" / f"{neg_img.stem}.txt"
            if not neg_lbl.is_file():
                raise ExperimentInputError(f"Falta etiqueta negativa: {neg_lbl}")
            if neg_lbl.stat().st_size != 0:
                raise ExperimentInputError(
                    f"La etiqueta negativa debe estar vacía (0 bytes): {neg_lbl}"
                )
            negative_paths.append(neg_img.resolve())

    all_train_paths = [*train_image_paths, *negative_paths]
    output_dir.mkdir(parents=True, exist_ok=True)
    train_list = output_dir / "train_hard_negative_balanced.txt"
    train_list.write_text(
        "".join(f"{path}\n" for path in all_train_paths),
        encoding="utf-8",
    )
    val_dir = (dataset_root / "images" / "val").resolve()
    dataset_yaml = output_dir / "dataset_hard_negative_balanced.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root.resolve()),
                "train": str(train_list.resolve()),
                "val": str(val_dir),
                "names": {0: "maize_leaf"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {
        "profile": "hard_negative_balanced",
        "input_train_images": len(train_rows),
        "negative_images_added": len(negative_paths),
        "full_frame_train_images": full_frame_count,
        "non_full_frame_train_images": len(train_rows) - full_frame_count,
        "output_train_entries": len(all_train_paths),
        "train_list": str(train_list.resolve()),
        "train_list_sha256": _sha256(train_list),
        "dataset_yaml": str(dataset_yaml.resolve()),
        "dataset_yaml_sha256": _sha256(dataset_yaml),
        "validation_split": str(val_dir),
        "test_included": False,
        "pilot_included": False,
    }
