#!/usr/bin/env python3
"""Exporta el segmentador a ONNX/TFLite, valida paridad y (opcional) evalúa el exportado.

Por defecto exporta el checkpoint servible declarado en ``config/segmentation.yaml``
(``<OUTPUT_ROOT>/leaf_detection/models/doctor_maiz_leaf_segmenter_best.pt``) y deja todo
bajo ``<OUTPUT_ROOT>/leaf_detection/exports/<sha12>/``.

Uso:
    python -m scripts.pipeline.export_leaf_segmenter
    python -m scripts.pipeline.export_leaf_segmenter --formats onnx,tflite
    python -m scripts.pipeline.export_leaf_segmenter --half --device 0
    python -m scripts.pipeline.export_leaf_segmenter --evaluate            # split val
    python -m scripts.pipeline.export_leaf_segmenter --evaluate --eval-split test \\
        --confirm-test true                                                # un solo uso

Sale con código 1 si algún gate (paridad o evaluación) falla.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

from src.config import PROJECT_ROOT, get_output_root, get_project_data_root
from src.export.segmenter_export import (
    EXPECTED_ULTRALYTICS_VERSION,
    ExportSummary,
    SegmenterExportError,
    export_checkpoint,
    export_directory,
    finalize_summary,
    normalize_formats,
    runtime_contract,
    stage_checkpoint,
    write_sidecars,
)
from src.export.segmenter_export_eval import (
    DEFAULT_MAX_MASK_MAP_DROP,
    compare_metrics,
    require_split,
    validate_model,
)
from src.export.segmenter_parity import (
    DEFAULT_MAX_CONFIDENCE_DIFF,
    DEFAULT_MIN_COUNT_AGREEMENT,
    DEFAULT_MIN_MEAN_TOP_IOU,
    DEFAULT_MIN_TOP_IOU,
    run_parity,
    sample_split_images,
)
from src.inference.full_dataset import load_segmentation_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("export_leaf_segmenter")


def _segmentation_section(config_path: Path) -> Mapping[str, Any]:
    config = load_segmentation_config(config_path)
    segmentation = config.get("segmentation")
    if not isinstance(segmentation, Mapping):
        raise SegmenterExportError("config: segmentation debe ser un mapping")
    return segmentation


def _segmenter(checkpoint: Path, segmentation: Mapping[str, Any], device: str) -> Any:
    from src.segmentation.leaf_segmenter import UltralyticsLeafSegmenter

    proposal = segmentation.get(
        "proposal_confidence_threshold", segmentation.get("confidence_threshold", 0.5)
    )
    return UltralyticsLeafSegmenter(
        checkpoint,
        image_size=int(segmentation["image_size"]),
        proposal_confidence_threshold=float(proposal),
        iou_threshold=float(segmentation["iou_threshold"]),
        max_detections=int(segmentation["max_detections"]),
        device=int(device) if device.isdigit() else device,
        expected_version=str(segmentation.get("ultralytics_version", EXPECTED_ULTRALYTICS_VERSION)),
    )


def build_parser() -> argparse.ArgumentParser:
    output_root = get_output_root()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "segmentation.yaml",
    )
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Checkpoint .pt; por defecto el servible del config")
    parser.add_argument("--formats", default="onnx", help="CSV: onnx,tflite")
    parser.add_argument("--half", action="store_true", help="Exportar en FP16")
    parser.add_argument("--int8", action="store_true", help="Cuantizar a INT8 (calibra con train)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export-root", type=Path,
                        default=output_root / "leaf_detection" / "exports")
    parser.add_argument("--dataset-root", type=Path,
                        default=get_project_data_root() / "leaf_detection" / "detector_dataset")
    parser.add_argument("--no-parity", action="store_true")
    parser.add_argument("--parity-split", default="val", choices=("train", "val"))
    parser.add_argument("--parity-samples", type=int, default=50)
    parser.add_argument("--min-mean-top-iou", type=float, default=DEFAULT_MIN_MEAN_TOP_IOU)
    parser.add_argument("--min-top-iou", type=float, default=DEFAULT_MIN_TOP_IOU)
    parser.add_argument("--min-count-agreement", type=float, default=DEFAULT_MIN_COUNT_AGREEMENT)
    parser.add_argument("--max-confidence-diff", type=float, default=DEFAULT_MAX_CONFIDENCE_DIFF)
    parser.add_argument("--evaluate", action="store_true",
                        help="Medir mAP del exportado vs. PyTorch sobre un split completo")
    parser.add_argument("--eval-split", default="val", choices=("val", "test"))
    parser.add_argument("--confirm-test", default="false",
                        help="'true' literal para permitir --eval-split test")
    parser.add_argument("--max-mask-map-drop", type=float, default=DEFAULT_MAX_MASK_MAP_DROP)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    segmentation = _segmentation_section(args.config)
    checkpoint = (
        args.checkpoint
        if args.checkpoint is not None
        else get_output_root() / str(segmentation["checkpoint"])
    ).resolve()
    formats = normalize_formats(args.formats)
    image_size = int(segmentation["image_size"])
    dataset_yaml = (args.dataset_root / "dataset.yaml").resolve()
    if args.evaluate:
        require_split(args.eval_split, confirm_test=args.confirm_test == "true")
    if (args.int8 or args.evaluate or not args.no_parity) and not dataset_yaml.is_file():
        raise SegmenterExportError(
            f"Falta el dataset en {dataset_yaml}; ejecute make leaf-segmentation-hf-download"
        )

    from src.export.segmenter_export import sha256_path

    export_dir = export_directory(args.export_root.resolve(), sha256_path(checkpoint))
    staged, source_sha = stage_checkpoint(checkpoint, export_dir)
    runtime = runtime_contract(segmentation)
    ultralytics_version = str(
        segmentation.get("ultralytics_version", EXPECTED_ULTRALYTICS_VERSION)
    )
    summary = ExportSummary(
        status="running",
        source_checkpoint=str(checkpoint),
        source_checkpoint_sha256=source_sha,
        export_dir=str(export_dir),
        image_size=image_size,
        ultralytics_version=ultralytics_version,
        runtime=runtime,
    )
    write_sidecars(export_dir, labels=summary.labels, runtime=runtime)

    reference = None
    for fmt in formats:
        logger.info("Exportando %s -> %s", checkpoint.name, fmt)
        artifact = export_checkpoint(
            staged,
            fmt,
            image_size=image_size,
            half=args.half,
            int8=args.int8,
            calibration_data=dataset_yaml if args.int8 else None,
            device=args.device,
            expected_version=summary.ultralytics_version,
        )
        summary.artifacts.append(artifact)
        logger.info("  %s (%d bytes, sha256=%s…)", artifact.path, artifact.size_bytes,
                    artifact.sha256[:12])

        if not args.no_parity:
            if reference is None:
                reference = _segmenter(staged, segmentation, args.device)
            exported = _segmenter(Path(artifact.path), segmentation, args.device)
            images = sample_split_images(args.dataset_root, args.parity_split, args.parity_samples)
            parity = run_parity(
                fmt,
                reference,
                exported,
                images,
                min_mean_top_iou=args.min_mean_top_iou,
                min_top_iou=args.min_top_iou,
                min_count_agreement=args.min_count_agreement,
                max_confidence_diff=args.max_confidence_diff,
            )
            summary.parity[fmt] = {"split": args.parity_split, **parity.to_dict()}
            logger.info("  paridad %s: passed=%s mean_top_iou=%.4f count_agreement=%.3f",
                        fmt, parity.passed, parity.mean_top_iou, parity.count_agreement_rate)

        if args.evaluate:
            project = export_dir / "evaluation"
            reference_metrics = validate_model(
                staged, dataset_yaml, args.eval_split, image_size=image_size,
                device=args.device, project=project, name=f"pt_{args.eval_split}",
            )
            exported_metrics = validate_model(
                Path(artifact.path), dataset_yaml, args.eval_split, image_size=image_size,
                device=args.device, project=project, name=f"{fmt}_{args.eval_split}",
            )
            evaluation = compare_metrics(
                fmt, args.eval_split, reference_metrics, exported_metrics,
                max_mask_map_drop=args.max_mask_map_drop,
            )
            summary.evaluation[fmt] = evaluation.to_dict()
            logger.info("  evaluación %s/%s: passed=%s caída mask mAP50-95=%.4f",
                        fmt, args.eval_split, evaluation.passed, evaluation.mask_map50_95_drop)

    if args.no_parity:
        summary.warnings.append("Paridad omitida explícitamente (--no-parity)")
    path = finalize_summary(summary, export_dir)
    logger.info("Resumen: %s (status=%s)", path, summary.status)
    return summary.to_dict()


def main() -> int:
    args = build_parser().parse_args()
    try:
        result = run(args)
    except SegmenterExportError as exc:
        logger.error("%s", exc)
        return 2
    print(json.dumps({"status": result["status"], "export_dir": result["export_dir"]}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
