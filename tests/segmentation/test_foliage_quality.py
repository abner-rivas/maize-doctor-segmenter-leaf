from __future__ import annotations

from collections.abc import Sequence
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing.segmented_leaf_processor import (
    MASK_BLACK,
    LeafMaskProcessorConfig,
    SegmentedLeafProcessingResult,
    SegmentedLeafProcessor,
)
from src.segmentation.foliage_quality import (
    DEFAULT_MIN_FOLIAGE_RATIO,
    assess_segmentation_with_foliage,
    compute_foliage_support_metrics,
)
from src.segmentation.leaf_segmenter import LeafInstance
from src.segmentation.quality import SegmentationStatus


def _mask(size: tuple[int, int], bbox: tuple[int, int, int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle(
        (bbox[0], bbox[1], bbox[2] - 1, bbox[3] - 1), fill=255
    )
    return mask


class _StaticSegmenter:
    def __init__(self, instances: Sequence[LeafInstance]) -> None:
        self.instances = tuple(instances)

    def segment(self, image: Image.Image) -> tuple[LeafInstance, ...]:
        return self.instances

    def to_metadata(self) -> dict[str, object]:
        return {"segmenter_model": "static", "proposal_confidence_threshold": 0.5}


class FoliageQualityTests(TestCase):
    def setUp(self) -> None:
        self.size = (100, 80)
        self.bbox = (20, 10, 80, 70)

    def _process(
        self,
        image: Image.Image,
        *,
        confidence: float = 0.95,
    ) -> SegmentedLeafProcessingResult:
        instance = LeafInstance(_mask(image.size, self.bbox), confidence, self.bbox, 0)
        processor = SegmentedLeafProcessor(
            _StaticSegmenter((instance,)),
            LeafMaskProcessorConfig(processing_profile=MASK_BLACK),
        )
        return processor.process(image)

    def test_healthy_green_leaf_is_reliable(self) -> None:
        image = Image.new("RGB", self.size, (30, 140, 45))
        processing = self._process(image)
        assert processing.mask is not None

        metrics = compute_foliage_support_metrics(image, processing.mask)
        assessment = assess_segmentation_with_foliage(processing, source_image=image)

        self.assertTrue(metrics.passed)
        self.assertIsNone(metrics.reason)
        self.assertAlmostEqual(metrics.foliage_pixel_ratio, 1.0)
        self.assertAlmostEqual(metrics.green_chlorophyll_ratio, 1.0)
        self.assertEqual(assessment.status, SegmentationStatus.RELIABLE)
        self.assertIsNone(assessment.reason)
        self.assertEqual(
            assessment.quality_gate_thresholds["min_foliage_pixel_ratio"],
            DEFAULT_MIN_FOLIAGE_RATIO,
        )

    def test_diseased_leaf_with_green_yellow_and_brown_remains_reliable(self) -> None:
        array = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        array[:, :34] = (30, 140, 45)
        array[:, 34:67] = (210, 190, 40)
        array[:, 67:] = (120, 75, 35)
        image = Image.fromarray(array, mode="RGB")
        processing = self._process(image)
        assert processing.mask is not None

        metrics = compute_foliage_support_metrics(image, processing.mask)
        assessment = assess_segmentation_with_foliage(processing, source_image=image)

        self.assertTrue(metrics.passed)
        self.assertIsNone(metrics.reason)
        self.assertAlmostEqual(metrics.foliage_pixel_ratio, 1.0)
        self.assertEqual(assessment.status, SegmentationStatus.RELIABLE)
        self.assertIsNone(assessment.reason)

    def test_pure_chlorotic_and_necrotic_bands_are_counted(self) -> None:
        array = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        array[:, :50] = (210, 150, 30)
        array[:, 50:] = (120, 55, 30)
        image = Image.fromarray(array, mode="RGB")
        mask = _mask(self.size, (0, 0, self.size[0], self.size[1]))

        metrics = compute_foliage_support_metrics(image, mask)

        self.assertTrue(metrics.passed)
        self.assertAlmostEqual(metrics.chlorotic_yellow_ratio, 0.5)
        self.assertAlmostEqual(metrics.necrotic_brown_ratio, 0.5)
        self.assertAlmostEqual(metrics.foliage_pixel_ratio, 1.0)

    def test_non_foliage_objects_are_downgraded_to_uncertain(self) -> None:
        non_foliage_colors = (
            ("metallic_gray_asphalt", (130, 132, 135)),
            ("blue_sky_or_car", (30, 80, 220)),
            ("bright_red_car", (220, 15, 20)),
        )
        for label, rgb in non_foliage_colors:
            with self.subTest(label=label):
                image = Image.new("RGB", self.size, rgb)
                processing = self._process(image)
                assert processing.mask is not None

                metrics = compute_foliage_support_metrics(image, processing.mask)
                assessment = assess_segmentation_with_foliage(
                    processing, source_image=image
                )

                self.assertFalse(metrics.passed)
                self.assertEqual(metrics.reason, "insufficient_foliage_content")
                self.assertAlmostEqual(metrics.foliage_pixel_ratio, 0.0)
                self.assertAlmostEqual(metrics.non_foliage_ratio, 1.0)
                self.assertEqual(assessment.status, SegmentationStatus.UNCERTAIN)
                self.assertEqual(assessment.reason, "insufficient_foliage_content")
                self.assertIn(
                    "insufficient_foliage_content", assessment.quality_gate_reasons
                )

    def test_empty_mask_and_validation_errors(self) -> None:
        image = Image.new("RGB", self.size, (30, 140, 45))
        empty_mask = Image.new("L", self.size, 0)

        empty_result = compute_foliage_support_metrics(image, empty_mask)
        self.assertFalse(empty_result.passed)
        self.assertEqual(empty_result.masked_pixel_count, 0)
        self.assertEqual(empty_result.foliage_pixel_ratio, 0.0)
        self.assertEqual(empty_result.reason, "empty_mask_for_foliage_check")

        valid_mask = _mask(self.size, self.bbox)
        for bad_ratio in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(bad_ratio=bad_ratio):
                with self.assertRaises(ValueError):
                    compute_foliage_support_metrics(
                        image, valid_mask, min_foliage_ratio=bad_ratio
                    )

        wrong_size_mask = Image.new("L", (50, 40), 255)
        with self.assertRaises(ValueError):
            compute_foliage_support_metrics(image, wrong_size_mask)

    def test_failed_base_assessment_is_not_overwritten(self) -> None:
        image = Image.new("RGB", self.size, (130, 132, 135))
        processing = self._process(image, confidence=0.40)

        assessment = assess_segmentation_with_foliage(processing, source_image=image)

        self.assertEqual(assessment.status, SegmentationStatus.FAILED)
        self.assertEqual(assessment.reason, "low_segmentation_confidence")
