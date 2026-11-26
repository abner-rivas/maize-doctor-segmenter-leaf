"""Hard negative mining and full-frame label auditing for leaf segmentation."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.data.segmentation_audit import polygon_area, polygon_touches_border

SPLITS: tuple[str, ...] = ("train", "val", "test")

_NEAR_FULL_FRAME_REASONS: frozenset[str] = frozenset(
    {
        "mask_near_full_image",
        "large_mask_low_compactness",
        "excessive_mask_area_ratio",
        "suspicious_large_mask_geometry",
    }
)
_NO_DETECTION_REASONS: frozenset[str] = frozenset({"no_proposals", "no_detection"})

HARD_CASE_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "category",
    "image_id",
    "relative_path",
    "class",
    "status",
    "reliability_status",
    "rejection_reason",
    "quality_gate_reasons",
    "confidence",
    "mask_area_ratio",
    "bbox_area_ratio",
    "mask_bbox_ratio",
    "normalized_perimeter",
    "num_proposals",
    "eligible_proposals",
)


@dataclass(frozen=True)
class PolygonFrameStats:
    """Frame-coverage and border-contact statistics for one YOLO-seg label file."""

    image_id: str
    split: str
    instance_count: int
    max_area_ratio: float
    touches_all_borders: bool
    is_full_frame: bool
    border_touch_count: int


def compute_polygon_area_ratio(coords: Sequence[tuple[float, float]]) -> float:
    """Compute normalized polygon area in ``[0, 1]`` using the shoelace formula."""
    return float(polygon_area(coords))


def _parse_yolo_seg_line(line: str) -> list[tuple[float, float]] | None:
    parts = line.strip().split()
    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
        return None
    try:
        values = [float(token) for token in parts[1:]]
    except ValueError:
        return None
    return [(values[idx], values[idx + 1]) for idx in range(0, len(values), 2)]


def _analyze_label_file(
    label_path: Path,
    split: str,
    *,
    full_frame_threshold: float,
    border_margin: float,
) -> PolygonFrameStats:
    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return PolygonFrameStats(
            image_id=label_path.stem,
            split=split,
            instance_count=0,
            max_area_ratio=0.0,
            touches_all_borders=False,
            is_full_frame=False,
            border_touch_count=0,
        )

    instance_count = 0
    max_area_ratio = 0.0
    border_flags = {
        "touches_left": False,
        "touches_right": False,
        "touches_top": False,
        "touches_bottom": False,
    }

    for raw_line in content.splitlines():
        if not raw_line.strip():
            continue
        coords = _parse_yolo_seg_line(raw_line)
        if coords is None:
            continue
        instance_count += 1
        area_ratio = compute_polygon_area_ratio(coords)
        if area_ratio > max_area_ratio:
            max_area_ratio = area_ratio
        touches = polygon_touches_border(coords, epsilon=border_margin)
        for key in border_flags:
            border_flags[key] = border_flags[key] or touches[key]

    border_touch_count = sum(1 for touched in border_flags.values() if touched)
    return PolygonFrameStats(
        image_id=label_path.stem,
        split=split,
        instance_count=instance_count,
        max_area_ratio=max_area_ratio,
        touches_all_borders=border_touch_count == 4,
        is_full_frame=max_area_ratio >= full_frame_threshold,
        border_touch_count=border_touch_count,
    )


def audit_full_frame_labels(
    dataset_root: Path,
    *,
    full_frame_threshold: float = 0.90,
    border_margin: float = 0.01,
) -> dict[str, Any]:
    """Audit YOLO-seg label files across train/val/test for full-frame coverage."""
    splits_summary: dict[str, Any] = {}
    total_images = 0
    total_background = 0
    total_full_frame = 0
    total_touching_all = 0

    for split in SPLITS:
        split_dir = dataset_root / "labels" / split
        label_files = sorted(split_dir.glob("*.txt")) if split_dir.is_dir() else []
        stats_list = [
            _analyze_label_file(
                path,
                split,
                full_frame_threshold=full_frame_threshold,
                border_margin=border_margin,
            )
            for path in label_files
        ]

        split_total = len(stats_list)
        background_images = sum(1 for item in stats_list if item.instance_count == 0)
        full_frame_items = [item for item in stats_list if item.is_full_frame]
        full_frame_images = len(full_frame_items)
        touching_all_borders_count = sum(1 for item in stats_list if item.touches_all_borders)
        top_examples = sorted(
            full_frame_items,
            key=lambda item: (-item.max_area_ratio, item.image_id),
        )[:20]

        splits_summary[split] = {
            "total_images": split_total,
            "background_images": background_images,
            "full_frame_images": full_frame_images,
            "full_frame_ratio": (full_frame_images / split_total) if split_total > 0 else 0.0,
            "touching_all_borders_count": touching_all_borders_count,
            "top_full_frame_examples": [asdict(item) for item in top_examples],
        }

        total_images += split_total
        total_background += background_images
        total_full_frame += full_frame_images
        total_touching_all += touching_all_borders_count

    return {
        "dataset_root": str(dataset_root),
        "full_frame_threshold": full_frame_threshold,
        "border_margin": border_margin,
        "splits": splits_summary,
        "totals": {
            "total_images": total_images,
            "background_images": total_background,
            "full_frame_images": total_full_frame,
            "full_frame_ratio": (total_full_frame / total_images) if total_images > 0 else 0.0,
            "touching_all_borders_count": total_touching_all,
        },
    }


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(float(stripped))
    except ValueError:
        return None


def _parse_reasons(raw: str | None) -> list[str]:
    if raw is None:
        return []
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in stripped.split(",") if part.strip()]


def _build_candidate_record(
    category: str,
    row: dict[str, str],
    *,
    reasons: list[str],
    confidence: float | None,
    mask_area_ratio: float | None,
    bbox_area_ratio: float | None,
    mask_bbox_ratio: float | None,
    normalized_perimeter: float | None,
    num_proposals: int | None,
    eligible_proposals: int | None,
) -> dict[str, Any]:
    return {
        "category": category,
        "image_id": row.get("image_id", ""),
        "relative_path": row.get("relative_path", ""),
        "class": row.get("class", ""),
        "status": row.get("status", ""),
        "reliability_status": row.get("reliability_status", ""),
        "rejection_reason": row.get("rejection_reason", ""),
        "quality_gate_reasons": reasons,
        "confidence": confidence,
        "mask_area_ratio": mask_area_ratio,
        "bbox_area_ratio": bbox_area_ratio,
        "mask_bbox_ratio": mask_bbox_ratio,
        "normalized_perimeter": normalized_perimeter,
        "num_proposals": num_proposals,
        "eligible_proposals": eligible_proposals,
    }


def mine_inference_hard_cases(manifest_csv: Path, *, top_k: int = 100) -> dict[str, Any]:
    """Summarize and extract priority hard-case candidates from an inference manifest CSV."""
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Inference manifest not found: {manifest_csv}")

    reliability_counts: Counter[str] = Counter({"reliable": 0, "uncertain": 0, "failed": 0})
    rejection_counts: Counter[str] = Counter()
    quality_gate_counts: Counter[str] = Counter()

    near_full_frame: list[dict[str, Any]] = []
    high_conf_rejected: list[dict[str, Any]] = []
    no_detection: list[dict[str, Any]] = []
    total_rows = 0

    with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_rows += 1
            reliability_status = (row.get("reliability_status") or "").strip()
            if reliability_status:
                reliability_counts[reliability_status] += 1

            rejection_reason = (row.get("rejection_reason") or "").strip()
            if rejection_reason:
                rejection_counts[rejection_reason] += 1

            reasons = _parse_reasons(row.get("quality_gate_reasons"))
            for reason in reasons:
                quality_gate_counts[reason] += 1

            confidence = _parse_float(row.get("confidence"))
            mask_area_ratio = _parse_float(row.get("mask_area_ratio"))
            bbox_area_ratio = _parse_float(row.get("bbox_area_ratio"))
            mask_bbox_ratio = _parse_float(row.get("mask_bbox_ratio"))
            normalized_perimeter = _parse_float(row.get("normalized_perimeter"))
            num_proposals = _parse_int(row.get("num_proposals"))
            eligible_proposals = _parse_int(row.get("eligible_proposals"))

            common_kwargs: dict[str, Any] = {
                "reasons": reasons,
                "confidence": confidence,
                "mask_area_ratio": mask_area_ratio,
                "bbox_area_ratio": bbox_area_ratio,
                "mask_bbox_ratio": mask_bbox_ratio,
                "normalized_perimeter": normalized_perimeter,
                "num_proposals": num_proposals,
                "eligible_proposals": eligible_proposals,
            }

            is_near_full_frame = (
                mask_area_ratio is not None and mask_area_ratio >= 0.90
            ) or any(
                reason in _NEAR_FULL_FRAME_REASONS
                for reason in [*reasons, rejection_reason]
                if reason
            )
            if is_near_full_frame:
                near_full_frame.append(
                    _build_candidate_record("near_full_frame_suspects", row, **common_kwargs)
                )

            if (
                reliability_status in {"uncertain", "failed"}
                and confidence is not None
                and confidence >= 0.50
                and (bool(rejection_reason) or bool(reasons))
            ):
                high_conf_rejected.append(
                    _build_candidate_record("high_confidence_rejected", row, **common_kwargs)
                )

            if num_proposals == 0 or rejection_reason in _NO_DETECTION_REASONS:
                no_detection.append(
                    _build_candidate_record("no_detection_failures", row, **common_kwargs)
                )

    near_full_frame.sort(
        key=lambda item: (
            -(item["mask_area_ratio"] if item["mask_area_ratio"] is not None else -1.0),
            -(item["confidence"] if item["confidence"] is not None else -1.0),
            str(item["image_id"]),
        )
    )
    high_conf_rejected.sort(
        key=lambda item: (
            -(item["confidence"] if item["confidence"] is not None else -1.0),
            str(item["image_id"]),
        )
    )
    no_detection.sort(key=lambda item: str(item["image_id"]))

    limit = max(0, top_k)
    candidates = {
        "near_full_frame_suspects": near_full_frame[:limit],
        "high_confidence_rejected": high_conf_rejected[:limit],
        "no_detection_failures": no_detection[:limit],
    }

    return {
        "manifest_csv": str(manifest_csv),
        "total_rows": total_rows,
        "top_k": top_k,
        "reliability_status_counts": dict(reliability_counts),
        "rejection_reason_counts": dict(
            sorted(rejection_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "quality_gate_reason_counts": dict(
            sorted(quality_gate_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "category_counts": {
            "near_full_frame_suspects": len(near_full_frame),
            "high_confidence_rejected": len(high_conf_rejected),
            "no_detection_failures": len(no_detection),
        },
        "candidates": candidates,
    }


def write_hard_case_candidates_csv_atomic(
    path: Path,
    candidates: Sequence[dict[str, Any]],
) -> None:
    """Write hard-case candidate rows atomically to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(
            handle,
            fieldnames=list(HARD_CASE_CANDIDATE_COLUMNS),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in candidates:
            serialized = dict(row)
            if isinstance(serialized.get("quality_gate_reasons"), list):
                serialized["quality_gate_reasons"] = json.dumps(
                    serialized["quality_gate_reasons"],
                    ensure_ascii=False,
                )
            writer.writerow(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
