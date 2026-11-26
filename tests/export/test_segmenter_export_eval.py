"""Tests for full-split exported model evaluation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase

from src.export.segmenter_export_eval import (
    ExportEvaluationError,
    SplitMetrics,
    compare_metrics,
    metrics_from_ultralytics,
    require_split,
)


class SegmenterExportEvalTests(TestCase):
    def test_require_split_protects_retained_test_split(self) -> None:
        self.assertEqual(require_split("val", confirm_test=False), "val")
        with self.assertRaises(ExportEvaluationError):
            require_split("test", confirm_test=False)
        self.assertEqual(require_split("test", confirm_test=True), "test")
        with self.assertRaises(ExportEvaluationError):
            require_split("train", confirm_test=True)

    def test_metrics_from_ultralytics_and_compare_metrics(self) -> None:
        fake = SimpleNamespace(
            box=SimpleNamespace(map50=0.90, map=0.80),
            seg=SimpleNamespace(map50=0.88, map=0.75),
        )
        ref = metrics_from_ultralytics("best.pt", fake)
        exp_ok = SplitMetrics("best.onnx", 0.90, 0.798, 0.88, 0.748)
        ev_ok = compare_metrics("onnx", "val", ref, exp_ok)
        self.assertTrue(ev_ok.passed)
        self.assertAlmostEqual(ev_ok.mask_map50_95_drop, 0.002, places=6)

        exp_bad = SplitMetrics("best.tflite", 0.85, 0.70, 0.80, 0.65)
        ev_bad = compare_metrics("tflite", "val", ref, exp_bad)
        self.assertFalse(ev_bad.passed)
        self.assertTrue(ev_bad.warnings)
