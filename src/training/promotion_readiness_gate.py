"""Pre-promotion readiness gate unifying negative FPR, mAP non-regression, and regime recall."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

DEFAULT_MAX_NEGATIVE_FPR = 0.02
DEFAULT_BASELINE_VAL_MASK_MAP50_95 = 0.935
DEFAULT_MAX_MAP50_95_DROP = 0.005
DEFAULT_MIN_FULL_FRAME_RECALL = 0.90
DEFAULT_MIN_FRAMED_RECALL = 0.85

STATUS_READY = "ready_for_promotion"
STATUS_BLOCKED = "blocked"


def _validate_unit_metric(value: float, name: str) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {value!r}")
    return numeric


@dataclass(frozen=True)
class PromotionReadinessReport:
    """Unified Phase 4 pre-promotion readiness evaluation report."""

    status: str
    passed: bool
    criteria: dict[str, dict[str, Any]]
    failed_criteria: list[str]
    summary_metrics: dict[str, Any]
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the report."""
        return asdict(self)


def evaluate_promotion_readiness(
    *,
    negative_fpr: float,
    candidate_val_mask_map50_95: float,
    full_frame_leaf_recall: float,
    framed_background_leaf_recall: float,
    full_frame_dice: float = 0.0,
    framed_background_dice: float = 0.0,
    max_negative_fpr: float = DEFAULT_MAX_NEGATIVE_FPR,
    baseline_val_mask_map50_95: float = DEFAULT_BASELINE_VAL_MASK_MAP50_95,
    max_map50_95_drop: float = DEFAULT_MAX_MAP50_95_DROP,
    min_full_frame_recall: float = DEFAULT_MIN_FULL_FRAME_RECALL,
    min_framed_recall: float = DEFAULT_MIN_FRAMED_RECALL,
) -> PromotionReadinessReport:
    """Evaluate all Phase 4 pre-promotion criteria and return a readiness report."""
    neg_fpr = _validate_unit_metric(negative_fpr, "negative_fpr")
    cand_map = _validate_unit_metric(candidate_val_mask_map50_95, "candidate_val_mask_map50_95")
    ff_recall = _validate_unit_metric(full_frame_leaf_recall, "full_frame_leaf_recall")
    framed_recall = _validate_unit_metric(
        framed_background_leaf_recall, "framed_background_leaf_recall"
    )
    ff_dice = _validate_unit_metric(full_frame_dice, "full_frame_dice")
    framed_dice = _validate_unit_metric(framed_background_dice, "framed_background_dice")

    max_neg_fpr = _validate_unit_metric(max_negative_fpr, "max_negative_fpr")
    baseline_map = _validate_unit_metric(
        baseline_val_mask_map50_95, "baseline_val_mask_map50_95"
    )
    max_drop = _validate_unit_metric(max_map50_95_drop, "max_map50_95_drop")
    min_ff = _validate_unit_metric(min_full_frame_recall, "min_full_frame_recall")
    min_framed = _validate_unit_metric(min_framed_recall, "min_framed_recall")

    min_allowed_map = max(0.0, baseline_map - max_drop)

    negative_fpr_passed = neg_fpr <= max_neg_fpr
    val_map_passed = cand_map >= min_allowed_map
    full_frame_passed = ff_recall >= min_ff
    framed_passed = framed_recall >= min_framed
    regime_passed = full_frame_passed and framed_passed

    criteria: dict[str, dict[str, Any]] = {
        "negative_fpr_gate": {
            "passed": negative_fpr_passed,
            "measured": neg_fpr,
            "threshold": max_neg_fpr,
            "operator": "<=",
            "description": (
                "False positive rate on negative controls (cars, hands, asphalt, sky)."
            ),
        },
        "val_map_non_regression_gate": {
            "passed": val_map_passed,
            "measured": cand_map,
            "threshold": min_allowed_map,
            "baseline": baseline_map,
            "max_drop": max_drop,
            "delta_vs_baseline": cand_map - baseline_map,
            "operator": ">=",
            "description": "Validation Mask mAP50-95 non-regression against promoted baseline.",
        },
        "disaggregated_regime_gate": {
            "passed": regime_passed,
            "measured": {
                "full_frame_leaf_recall": ff_recall,
                "framed_background_leaf_recall": framed_recall,
            },
            "threshold": {
                "full_frame_leaf_recall": min_ff,
                "framed_background_leaf_recall": min_framed,
            },
            "full_frame_leaf_recall": {
                "passed": full_frame_passed,
                "measured": ff_recall,
                "threshold": min_ff,
                "operator": ">=",
            },
            "framed_background_leaf_recall": {
                "passed": framed_passed,
                "measured": framed_recall,
                "threshold": min_framed,
                "operator": ">=",
            },
            "full_frame_dice": ff_dice,
            "framed_background_dice": framed_dice,
            "description": (
                "Disaggregated recall on full-frame (>=90% area) and framed-background leaves."
            ),
        },
    }

    failed_criteria = [name for name, details in criteria.items() if not bool(details["passed"])]
    passed = len(failed_criteria) == 0
    status = STATUS_READY if passed else STATUS_BLOCKED

    summary_metrics: dict[str, Any] = {
        "negative_fpr": neg_fpr,
        "max_negative_fpr": max_neg_fpr,
        "candidate_val_mask_map50_95": cand_map,
        "baseline_val_mask_map50_95": baseline_map,
        "min_allowed_val_mask_map50_95": min_allowed_map,
        "full_frame_leaf_recall": ff_recall,
        "min_full_frame_recall": min_ff,
        "framed_background_leaf_recall": framed_recall,
        "min_framed_recall": min_framed,
        "full_frame_dice": ff_dice,
        "framed_background_dice": framed_dice,
    }

    return PromotionReadinessReport(
        status=status,
        passed=passed,
        criteria=criteria,
        failed_criteria=failed_criteria,
        summary_metrics=summary_metrics,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )


def _status_badge(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def format_promotion_readiness_markdown(report: PromotionReadinessReport) -> str:
    """Render a Markdown summary table and verdict for a PromotionReadinessReport."""
    neg_gate = report.criteria["negative_fpr_gate"]
    map_gate = report.criteria["val_map_non_regression_gate"]
    regime_gate = report.criteria["disaggregated_regime_gate"]
    ff_gate = regime_gate["full_frame_leaf_recall"]
    framed_gate = regime_gate["framed_background_leaf_recall"]

    verdict_label = "PASS (ready_for_promotion)" if report.passed else "FAIL (blocked)"
    lines = [
        "# Promotion Readiness Gate Report",
        "",
        f"- **Verdict**: `{verdict_label}`",
        f"- **Status**: `{report.status}`",
        f"- **Created UTC**: `{report.created_utc}`",
        (
            f"- **Failed Criteria**: `{', '.join(report.failed_criteria)}`"
            if report.failed_criteria
            else "- **Failed Criteria**: `none`"
        ),
        "",
        "## Criteria Evaluation",
        "",
        "| Criterion | Measured | Threshold | Status |",
        "| --- | --- | --- | --- |",
        (
            f"| `negative_fpr_gate` | `{neg_gate['measured']:.4f}` | "
            f"`<= {neg_gate['threshold']:.4f}` | `{_status_badge(bool(neg_gate['passed']))}` |"
        ),
        (
            f"| `val_map_non_regression_gate` | `{map_gate['measured']:.5f}` | "
            f"`>= {map_gate['threshold']:.5f}` | `{_status_badge(bool(map_gate['passed']))}` |"
        ),
        (
            f"| `disaggregated_regime_gate` (overall) | "
            f"`ff={ff_gate['measured']:.4f}, framed={framed_gate['measured']:.4f}` | "
            f"`ff>={ff_gate['threshold']:.2f}, framed>={framed_gate['threshold']:.2f}` | "
            f"`{_status_badge(bool(regime_gate['passed']))}` |"
        ),
        (
            f"| ↳ `full_frame_leaf_recall` | `{ff_gate['measured']:.4f}` | "
            f"`>= {ff_gate['threshold']:.4f}` | `{_status_badge(bool(ff_gate['passed']))}` |"
        ),
        (
            f"| ↳ `framed_background_leaf_recall` | `{framed_gate['measured']:.4f}` | "
            f"`>= {framed_gate['threshold']:.4f}` | "
            f"`{_status_badge(bool(framed_gate['passed']))}` |"
        ),
        "",
    ]
    return "\n".join(lines)
