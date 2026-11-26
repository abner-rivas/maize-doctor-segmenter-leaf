"""Tests for segmenter ONNX/TFLite export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from src.export.segmenter_export import (
    ExportSummary,
    SegmenterExportError,
    export_checkpoint,
    export_directory,
    finalize_summary,
    normalize_formats,
    runtime_contract,
    sha256_path,
    stage_checkpoint,
    write_sidecars,
)


class SegmenterExportTests(TestCase):
    def test_normalize_formats_deduplicates_and_rejects_unknown(self) -> None:
        self.assertEqual(normalize_formats("onnx, tflite, onnx"), ("onnx", "tflite"))
        self.assertEqual(normalize_formats(["TFLITE"]), ("tflite",))
        with self.assertRaises(SegmenterExportError):
            normalize_formats("coreml")
        with self.assertRaises(SegmenterExportError):
            normalize_formats(" , ")

    def test_runtime_contract_extracts_inference_fields_only(self) -> None:
        contract = runtime_contract(
            {
                "model": "yolo26n-seg",
                "image_size": 640,
                "proposal_confidence_threshold": 0.2,
                "unused_extra": "ignored",
            }
        )
        self.assertEqual(
            contract,
            {
                "model": "yolo26n-seg",
                "image_size": 640,
                "proposal_confidence_threshold": 0.2,
            },
        )

    def test_stage_checkpoint_copies_and_verifies_hash(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "best.pt"
            source.write_bytes(b"fake-pt-weights")
            target_dir = export_directory(root / "exports", sha256_path(source))
            staged, digest = stage_checkpoint(source, target_dir)
            self.assertTrue(staged.is_file())
            self.assertEqual(digest, sha256_path(source))
            self.assertEqual(sha256_path(staged), digest)

    def test_stage_checkpoint_rejects_non_pt(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "best.onnx"
            bad.write_bytes(b"onnx")
            with self.assertRaises(SegmenterExportError):
                stage_checkpoint(bad, Path(tmp) / "out")

    def test_export_checkpoint_validates_flags_and_records_artifact(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staged = root / "doctor_maiz_leaf_segmenter.pt"
            staged.write_bytes(b"pt")
            with self.assertRaises(SegmenterExportError):
                export_checkpoint(staged, "onnx", image_size=640, half=True, int8=True)
            with self.assertRaises(SegmenterExportError):
                export_checkpoint(staged, "tflite", image_size=640, int8=True)

            exported_file = root / "doctor_maiz_leaf_segmenter.onnx"

            class _FakeYOLO:
                def __init__(self, path: str, task: str = "segment") -> None:
                    self.path = path
                    self.task = task

                def export(self, **kwargs: object) -> str:
                    exported_file.write_bytes(b"onnx-bytes")
                    return str(exported_file)

            with patch(
                "src.export.segmenter_export._require_ultralytics",
                return_value=_FakeYOLO,
            ):
                artifact = export_checkpoint(staged, "onnx", image_size=640)
            self.assertEqual(artifact.format, "onnx")
            self.assertEqual(artifact.size_bytes, len(b"onnx-bytes"))
            self.assertEqual(artifact.sha256, sha256_path(exported_file))

    def test_write_sidecars_and_finalize_summary_gate_status(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp)
            write_sidecars(export_dir, labels={"0": "maize_leaf"}, runtime={"image_size": 640})
            self.assertEqual(
                json.loads((export_dir / "labels.json").read_text(encoding="utf-8")),
                {"0": "maize_leaf"},
            )
            summary = ExportSummary(
                status="running",
                source_checkpoint="best.pt",
                source_checkpoint_sha256="abc",
                export_dir=str(export_dir),
                image_size=640,
                ultralytics_version="8.4.104",
                parity={"onnx": {"passed": True}},
                evaluation={"onnx": {"passed": False}},
            )
            path = finalize_summary(summary, export_dir)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "failed")
            self.assertIn("evaluation:onnx", payload["warnings"][0])
