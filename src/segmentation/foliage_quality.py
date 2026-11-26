"""Semantic HSV foliage-support verification for the segmentation quality gate."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from src.segmentation.quality import (
    SegmentationAssessment,
    SegmentationQualityGateConfig,
    SegmentationStatus,
    assess_segmentation,
)

if TYPE_CHECKING:
    from src.preprocessing.segmented_leaf_processor import SegmentedLeafProcessingResult

DEFAULT_MIN_FOLIAGE_RATIO = 0.15


def _validate_min_foliage_ratio(min_foliage_ratio: float) -> float:
    if (
        isinstance(min_foliage_ratio, bool)
        or not math.isfinite(min_foliage_ratio)
        or not 0.0 <= min_foliage_ratio <= 1.0
    ):
        raise ValueError("min_foliage_ratio debe estar entre 0.0 y 1.0")
    return float(min_foliage_ratio)


@dataclass(frozen=True)
class FoliageCheckResult:
    """HSV vegetation-content ratios and pass/fail outcome within a leaf mask."""

    foliage_pixel_ratio: float
    green_chlorophyll_ratio: float
    chlorotic_yellow_ratio: float
    necrotic_brown_ratio: float
    non_foliage_ratio: float
    masked_pixel_count: int
    min_foliage_ratio_threshold: float
    passed: bool
    reason: str | None

    def to_metadata(self) -> dict[str, object]:
        return {
            "foliage_pixel_ratio": self.foliage_pixel_ratio,
            "green_chlorophyll_ratio": self.green_chlorophyll_ratio,
            "chlorotic_yellow_ratio": self.chlorotic_yellow_ratio,
            "necrotic_brown_ratio": self.necrotic_brown_ratio,
            "non_foliage_ratio": self.non_foliage_ratio,
            "masked_pixel_count": self.masked_pixel_count,
            "min_foliage_ratio_threshold": self.min_foliage_ratio_threshold,
            "foliage_check_passed": self.passed,
            "foliage_check_reason": self.reason,
        }


def compute_foliage_support_metrics(
    image: Image.Image,
    mask: Image.Image,
    *,
    min_foliage_ratio: float = DEFAULT_MIN_FOLIAGE_RATIO,
) -> FoliageCheckResult:
    """Measure maize-foliage HSV support inside the segmented mask.

    Uses Pillow's 8-bit HSV representation (H, S, V in ``[0, 255]``) and three
    disjoint bands covering healthy chlorophyll green, chlorotic yellow, and
    necrotic brown tissue.
    """
    threshold = _validate_min_foliage_ratio(min_foliage_ratio)
    if image.size != mask.size:
        raise ValueError(
            f"image.size {image.size} no coincide con mask.size {mask.size}"
        )

    active_mask = np.asarray(mask.convert("L"), dtype=np.uint8) > 0
    masked_pixel_count = int(np.count_nonzero(active_mask))
    if masked_pixel_count == 0:
        return FoliageCheckResult(
            foliage_pixel_ratio=0.0,
            green_chlorophyll_ratio=0.0,
            chlorotic_yellow_ratio=0.0,
            necrotic_brown_ratio=0.0,
            non_foliage_ratio=0.0,
            masked_pixel_count=0,
            min_foliage_ratio_threshold=threshold,
            passed=False,
            reason="empty_mask_for_foliage_check",
        )

    hsv = np.asarray(image.convert("RGB").convert("HSV"), dtype=np.uint8)
    h = hsv[..., 0][active_mask]
    s = hsv[..., 1][active_mask]
    v = hsv[..., 2][active_mask]

    green_mask = (h >= 32) & (h <= 115) & (s >= 25) & (v >= 25)
    yellow_mask = (h >= 18) & (h < 32) & (s >= 30) & (v >= 40)
    brown_mask = (
        (h >= 8) & (h < 18) & (s >= 25) & (s <= 220) & (v >= 25) & (v <= 200)
    )
    foliage_mask = green_mask | yellow_mask | brown_mask

    green_ratio = float(np.count_nonzero(green_mask)) / masked_pixel_count
    yellow_ratio = float(np.count_nonzero(yellow_mask)) / masked_pixel_count
    brown_ratio = float(np.count_nonzero(brown_mask)) / masked_pixel_count
    foliage_ratio = float(np.count_nonzero(foliage_mask)) / masked_pixel_count
    non_foliage_ratio = float(
        masked_pixel_count - int(np.count_nonzero(foliage_mask))
    ) / masked_pixel_count

    passed = foliage_ratio >= threshold
    return FoliageCheckResult(
        foliage_pixel_ratio=foliage_ratio,
        green_chlorophyll_ratio=green_ratio,
        chlorotic_yellow_ratio=yellow_ratio,
        necrotic_brown_ratio=brown_ratio,
        non_foliage_ratio=non_foliage_ratio,
        masked_pixel_count=masked_pixel_count,
        min_foliage_ratio_threshold=threshold,
        passed=passed,
        reason=None if passed else "insufficient_foliage_content",
    )


def assess_segmentation_with_foliage(
    result: SegmentedLeafProcessingResult,
    *,
    source_image: Image.Image | None = None,
    min_foliage_ratio: float = DEFAULT_MIN_FOLIAGE_RATIO,
    reject_multiple_eligible: bool = False,
    quality_gate: SegmentationQualityGateConfig | None = None,
) -> SegmentationAssessment:
    """Compose ``assess_segmentation`` with an HSV foliage-content check."""
    threshold = _validate_min_foliage_ratio(min_foliage_ratio)
    base = assess_segmentation(
        result,
        reject_multiple_eligible=reject_multiple_eligible,
        quality_gate=quality_gate,
    )
    image_for_check = source_image if source_image is not None else result.processed_image
    if image_for_check is None or result.mask is None or image_for_check.size != result.mask.size:
        return base

    foliage = compute_foliage_support_metrics(
        image_for_check,
        result.mask,
        min_foliage_ratio=threshold,
    )
    metrics = {**base.quality_gate_metrics, **foliage.to_metadata()}
    thresholds = {**base.quality_gate_thresholds, "min_foliage_pixel_ratio": threshold}

    if base.status == SegmentationStatus.RELIABLE and not foliage.passed:
        return replace(
            base,
            status=SegmentationStatus.UNCERTAIN,
            reason="insufficient_foliage_content",
            quality_gate_reasons=(*base.quality_gate_reasons, "insufficient_foliage_content"),
            quality_gate_metrics=metrics,
            quality_gate_thresholds=thresholds,
        )

    return replace(
        base,
        quality_gate_metrics=metrics,
        quality_gate_thresholds=thresholds,
    )
