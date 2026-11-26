"""Tests for negative sample preparation and hard-negative balanced sampling."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

from scripts.dataset import prepare_negative_samples as cli_script
from src.data.negative_samples import NegativeSampleError, prepare_negative_samples
from src.training.segmentation_experiments import (
    ExperimentInputError,
    materialize_hard_negative_balanced_dataset,
)


def _write_rgb_image(
    path: Path,
    color: tuple[int, int, int],
    size: tuple[int, int] = (32, 32),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG", quality=95)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_synthetic_dataset(root: Path) -> dict[str, str]:
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "images" / "test").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)

    full_img = _write_rgb_image(root / "images" / "train" / "leaf_full.jpg", (10, 120, 20))
    part_img = _write_rgb_image(root / "images" / "train" / "leaf_part.jpg", (20, 150, 30))
    test_img = _write_rgb_image(root / "images" / "test" / "retained_test.jpg", (30, 180, 40))

    # Full-frame square covering 0.98 * 0.98 = 0.9604 >= 0.95
    (root / "labels" / "train" / "leaf_full.txt").write_text(
        "0 0.01 0.01 0.99 0.01 0.99 0.99 0.01 0.99\n",
        encoding="utf-8",
    )
    # Smaller leaf covering 0.4 * 0.4 = 0.16 < 0.95
    (root / "labels" / "train" / "leaf_part.txt").write_text(
        "0 0.30 0.30 0.70 0.30 0.70 0.70 0.30 0.70\n",
        encoding="utf-8",
    )

    hashes = {
        "train_full": _sha256(full_img),
        "train_part": _sha256(part_img),
        "test": _sha256(test_img),
    }
    rows = [
        {
            "split": "train",
            "filename": "leaf_full.jpg",
            "source_dataset": "corn",
            "materialized_image_path": "images/train/leaf_full.jpg",
            "materialized_label_path": "labels/train/leaf_full.txt",
            "image_sha256": hashes["train_full"],
        },
        {
            "split": "train",
            "filename": "leaf_part.jpg",
            "source_dataset": "corn",
            "materialized_image_path": "images/train/leaf_part.jpg",
            "materialized_label_path": "labels/train/leaf_part.txt",
            "image_sha256": hashes["train_part"],
        },
        {
            "split": "test",
            "filename": "retained_test.jpg",
            "source_dataset": "corn",
            "materialized_image_path": "images/test/retained_test.jpg",
            "materialized_label_path": "labels/test/retained_test.txt",
            "image_sha256": hashes["test"],
        },
    ]
    with (root / "manifests" / "split_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return hashes


def test_prepare_negative_samples_creates_empty_labels_and_deduplicates(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw_negatives"
    out_dir = tmp_path / "negative_samples"
    dataset_root = tmp_path / "leaf_detection" / "detector_dataset"
    _create_synthetic_dataset(dataset_root)

    first = _write_rgb_image(source_dir / "car.jpg", (200, 10, 10))
    _write_rgb_image(source_dir / "soil.jpg", (110, 80, 50))
    # Exact byte duplicate of car.jpg under another filename
    (source_dir / "car_dup.jpg").write_bytes(first.read_bytes())

    lock = prepare_negative_samples(source_dir, out_dir, dataset_root=dataset_root)

    assert lock["negative_count"] == 2
    assert lock["duplicates_skipped"] == 1
    assert len(lock["hashes"]) == 2

    for stem in ("car", "soil"):
        assert (out_dir / "images" / "train" / f"{stem}.jpg").is_file()
        lbl = out_dir / "labels" / "train" / f"{stem}.txt"
        assert lbl.is_file()
        assert lbl.stat().st_size == 0

    with (out_dir / "negative_manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 2
    assert set(manifest_rows[0]) == {
        "image_id",
        "filename",
        "sha256",
        "width",
        "height",
        "image_path",
        "label_path",
    }
    lock_json = json.loads((out_dir / "negative_lock.json").read_text(encoding="utf-8"))
    assert lock_json["negative_count"] == 2
    assert lock_json["manifest_sha256"] == _sha256(out_dir / "negative_manifest.csv")


def test_prepare_negative_samples_rejects_split_and_pilot_collisions(tmp_path: Path) -> None:
    leaf_root = tmp_path / "leaf_detection"
    dataset_root = leaf_root / "detector_dataset"
    _create_synthetic_dataset(dataset_root)

    # Collision with split_manifest.csv
    source_split_collision = tmp_path / "neg_split_collision"
    source_split_collision.mkdir(parents=True)
    (source_split_collision / "leaked.jpg").write_bytes(
        (dataset_root / "images" / "test" / "retained_test.jpg").read_bytes()
    )
    with pytest.raises(NegativeSampleError, match="Colisión de SHA-256"):
        prepare_negative_samples(
            source_split_collision,
            tmp_path / "out_split",
            dataset_root=dataset_root,
        )

    # Collision with pilot directory
    pilot_dir = leaf_root / "pilot"
    pilot_img = _write_rgb_image(pilot_dir / "pilot_leaf.jpg", (50, 200, 50))
    source_pilot_collision = tmp_path / "neg_pilot_collision"
    source_pilot_collision.mkdir(parents=True)
    (source_pilot_collision / "pilot_dup.jpg").write_bytes(pilot_img.read_bytes())
    with pytest.raises(NegativeSampleError, match="Colisión de SHA-256"):
        prepare_negative_samples(
            source_pilot_collision,
            tmp_path / "out_pilot",
            dataset_root=dataset_root,
        )


def test_prepare_negative_samples_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_dir = tmp_path / "cli_src"
    out_dir = tmp_path / "cli_out"
    dataset_root = tmp_path / "dataset"
    _create_synthetic_dataset(dataset_root)
    _write_rgb_image(source_dir / "hand.jpg", (180, 140, 120))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_negative_samples.py",
            "--source-dir",
            str(source_dir),
            "--output-dir",
            str(out_dir),
            "--dataset-root",
            str(dataset_root),
        ],
    )
    cli_script.main()
    captured = json.loads(capsys.readouterr().out)
    assert captured["negative_count"] == 1
    assert (out_dir / "labels" / "train" / "hand.txt").stat().st_size == 0


def test_materialize_hard_negative_balanced_without_and_with_negatives(tmp_path: Path) -> None:
    leaf_root = tmp_path / "leaf_detection"
    dataset_root = leaf_root / "detector_dataset"
    _create_synthetic_dataset(dataset_root)

    # Without negatives_dir
    meta_no_neg = materialize_hard_negative_balanced_dataset(
        dataset_root,
        tmp_path / "exp_no_neg",
    )
    assert meta_no_neg["profile"] == "hard_negative_balanced"
    assert meta_no_neg["input_train_images"] == 2
    assert meta_no_neg["negative_images_added"] == 0
    assert meta_no_neg["full_frame_train_images"] == 1
    assert meta_no_neg["non_full_frame_train_images"] == 1
    assert meta_no_neg["output_train_entries"] == 2
    assert meta_no_neg["test_included"] is False
    assert meta_no_neg["pilot_included"] is False

    generated_yaml = yaml.safe_load(
        Path(str(meta_no_neg["dataset_yaml"])).read_text(encoding="utf-8")
    )
    assert "test" not in generated_yaml
    assert generated_yaml["val"] == str((dataset_root / "images" / "val").resolve())

    # With negatives_dir
    raw_neg = tmp_path / "raw_neg"
    _write_rgb_image(raw_neg / "sky.jpg", (120, 170, 230))
    neg_dir = tmp_path / "neg_prepared"
    prepare_negative_samples(raw_neg, neg_dir, dataset_root=dataset_root)

    meta_with_neg = materialize_hard_negative_balanced_dataset(
        dataset_root,
        tmp_path / "exp_with_neg",
        negatives_dir=neg_dir,
    )
    assert meta_with_neg["negative_images_added"] == 1
    assert meta_with_neg["output_train_entries"] == 3
    train_lines = Path(str(meta_with_neg["train_list"])).read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 3
    assert any("sky.jpg" in line for line in train_lines)
    assert all("retained_test" not in line for line in train_lines)
    assert meta_with_neg["test_included"] is False


def test_materialize_hard_negative_balanced_rejects_non_empty_negative_label(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "detector_dataset"
    _create_synthetic_dataset(dataset_root)

    bad_neg = tmp_path / "bad_negatives"
    _write_rgb_image(bad_neg / "images" / "train" / "fake.jpg", (10, 10, 10))
    (bad_neg / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (bad_neg / "labels" / "train" / "fake.txt").write_text(
        "0 0.1 0.1 0.5 0.1 0.5 0.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ExperimentInputError, match="vacía"):
        materialize_hard_negative_balanced_dataset(
            dataset_root,
            tmp_path / "exp_bad",
            negatives_dir=bad_neg,
        )
