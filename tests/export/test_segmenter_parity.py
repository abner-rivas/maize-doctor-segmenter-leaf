"""Tests for instance-level export parity verification."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from src.export.segmenter_parity import (
    SimpleInstance,
    aggregate_parity,
    compare_instances,
    greedy_match,
    mask_iou,
    run_parity,
    sample_split_images,
)
from src.segmentation.leaf_segmenter import LeafInstance


def _box_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


class SegmenterParityTests(TestCase):
    def test_mask_iou_handles_identical_disjoint_and_empty(self) -> None:
        a = _box_mask(10, 10, 0, 0, 5, 5)
        b = _box_mask(10, 10, 5, 5, 10, 10)
        empty = np.zeros((10, 10), dtype=bool)
        self.assertEqual(mask_iou(a, a), 1.0)
        self.assertEqual(mask_iou(a, b), 0.0)
        self.assertEqual(mask_iou(empty, empty), 1.0)

    def test_greedy_match_and_compare_instances(self) -> None:
        ref = [
            SimpleInstance(_box_mask(20, 20, 0, 0, 10, 10), 0.9),
            SimpleInstance(_box_mask(20, 20, 10, 10, 20, 20), 0.6),
        ]
        exp = [
            SimpleInstance(_box_mask(20, 20, 10, 10, 20, 20), 0.62),
            SimpleInstance(_box_mask(20, 20, 0, 0, 10, 10), 0.88),
        ]
        pairs = greedy_match(ref, exp)
        self.assertEqual(len(pairs), 2)
        row = compare_instances("img.jpg", ref, exp)
        self.assertTrue(row.count_match)
        self.assertEqual(row.top_iou, 1.0)
        self.assertAlmostEqual(row.max_confidence_diff, 0.02, places=6)
        self.assertEqual(row.unmatched_reference, 0)
        self.assertEqual(row.unmatched_exported, 0)

    def test_aggregate_parity_passes_and_warns_on_small_sample(self) -> None:
        row = compare_instances(
            "a.jpg",
            [SimpleInstance(_box_mask(10, 10, 0, 0, 8, 8), 0.9)],
            [SimpleInstance(_box_mask(10, 10, 0, 0, 8, 8), 0.89)],
        )
        summary = aggregate_parity("onnx", [row])
        self.assertTrue(summary.passed)
        self.assertEqual(summary.mean_top_iou, 1.0)
        self.assertTrue(summary.warnings)

    def test_aggregate_parity_fails_when_drop_exceeds_threshold(self) -> None:
        row = compare_instances(
            "a.jpg",
            [SimpleInstance(_box_mask(10, 10, 0, 0, 8, 8), 0.9)],
            [],
        )
        summary = aggregate_parity("onnx", [row])
        self.assertFalse(summary.passed)
        self.assertEqual(summary.min_top_iou, 0.0)

    def test_run_parity_and_sample_split_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_dir = root / "images" / "val"
            val_dir.mkdir(parents=True)
            img_path = val_dir / "001.jpg"
            Image.new("RGB", (16, 16), (0, 128, 0)).save(img_path)
            sampled = sample_split_images(root, "val", 5)
            self.assertEqual(sampled, [img_path])

            mask_img = Image.new("L", (16, 16), 0)
            mask_img.paste(255, (2, 2, 12, 12))
            instance = LeafInstance(
                mask=mask_img,
                confidence=0.92,
                bbox=(2, 2, 12, 12),
                source_index=0,
            )

            class _FakeSegmenter:
                def segment(self, image: Image.Image) -> tuple[LeafInstance, ...]:
                    return (instance,)

                def to_metadata(self) -> dict[str, object]:
                    return {}

            summary = run_parity("onnx", _FakeSegmenter(), _FakeSegmenter(), sampled)
            self.assertTrue(summary.passed)
            self.assertEqual(summary.n_images, 1)
            self.assertEqual(summary.mean_top_iou, 1.0)
