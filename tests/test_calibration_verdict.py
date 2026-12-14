"""Tests for Stage 3 calibration, ECE, Wilson LCB, and Eqs. 6-8 aggregation."""

import math

import numpy as np

from cmcv.aggregator import (
    EvidenceAggregator,
    analytical_union_fp_rate,
    scope_adjusted_theta_plus,
    target_per_page_fp_rate,
)
from cmcv.calibration import (
    IsotonicCalibrator,
    PerTypeCalibrator,
    TemperatureScaler,
    compute_ece,
    fit_wilson_lcb_threshold,
    wilson_lower_bound,
)
from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, ClaimType, Verdict, VerifierEvidence


def test_temperature_and_isotonic_calibration_ece_and_zero_invariant() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=200)
    # Overconfident raw probs (too sharp)
    raw_p = 1.0 / (1.0 + np.exp(-logits * 3.0))
    true_p = 1.0 / (1.0 + np.exp(-logits))
    labels = (rng.uniform(0.0, 1.0, size=200) < true_p).astype(int)

    ece_before = compute_ece(raw_p, labels)
    ts = TemperatureScaler().fit(raw_p, labels)
    ece_after_ts = compute_ece(ts.transform(raw_p), labels)
    assert ece_after_ts < ece_before

    iso = IsotonicCalibrator().fit(raw_p, labels)
    ece_after_iso = compute_ece(iso.transform(raw_p), labels)
    assert ece_after_iso <= ece_before

    cal = PerTypeCalibrator(method="temperature")
    cal.fit_type(ClaimType.OBJ, raw_p, labels, raw_p, labels)
    assert cal.calibrate_scores(ClaimType.OBJ, 0.0, 0.0) == (0.0, 0.0)


def test_wilson_lcb_and_threshold_fitting() -> None:
    lcb = wilson_lower_bound(98, 100, z=1.96)
    assert 0.90 < lcb < 0.99
    scores = [0.2, 0.4, 0.6, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97, 0.99]
    labels = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    thresh = fit_wilson_lcb_threshold(scores, labels, target_precision=0.60, z=1.96)
    assert thresh >= 0.8


def test_eq7_scope_dependent_thresholds_and_bounds() -> None:
    # 1 - (1 - 0.05)^1 == 0.05; grows monotonically with |J_i|
    r1 = analytical_union_fp_rate(1, 0.05)
    r5 = analytical_union_fp_rate(5, 0.05)
    assert math.isclose(r1, 0.05, abs_tol=1e-9)
    assert r5 > r1

    # Target per-page rate satisfies (1 - p_page)^k == 1 - eps
    p_page = target_per_page_fp_rate(5, 0.05)
    assert math.isclose(1.0 - (1.0 - p_page) ** 5, 0.05, abs_tol=1e-9)

    t1 = scope_adjusted_theta_plus(0.65, scope_size=1, alpha_base=0.06)
    t5 = scope_adjusted_theta_plus(0.65, scope_size=5, alpha_base=0.06)
    assert math.isclose(t1, 0.65, abs_tol=1e-9)
    assert t5 > t1


def test_eq6_eq8_verdicts_conflict_vs_insufficient_and_page_mismatch() -> None:
    agg = EvidenceAggregator()
    claim = AtomicClaim(
        claim_id="c1",
        text="dog on page 1",
        quote="dog on page 1",
        claim_type=ClaimType.OBJ,
        span=(0, 13),
        cited_pages=[1],
    )

    # Conflict: S+ >= theta+ AND S- >= theta- -> Unverifiable with CauseTag.CONFLICT
    evs_conflict = [
        VerifierEvidence(page_idx=1, sigma_plus=0.90, sigma_minus=0.10, raw_sigma_plus=0.90, raw_sigma_minus=0.10, bbox=BoundingBox(x1=0.1, y1=0.1, x2=0.3, y2=0.3, confidence=0.9)),
        VerifierEvidence(page_idx=2, sigma_plus=0.05, sigma_minus=0.88, raw_sigma_plus=0.05, raw_sigma_minus=0.88),
    ]
    res_conf = agg.aggregate(claim, evs_conflict)
    assert res_conf.verdict == Verdict.UNVERIFIABLE
    assert res_conf.cause_tag == CauseTag.CONFLICT

    # Low reliability: below thresholds -> CauseTag.LOW_RELIABILITY
    evs_low = [VerifierEvidence(page_idx=1, sigma_plus=0.40, sigma_minus=0.30, raw_sigma_plus=0.40, raw_sigma_minus=0.30)]
    res_low = agg.aggregate(claim, evs_low)
    assert res_low.verdict == Verdict.UNVERIFIABLE
    assert res_low.cause_tag == CauseTag.LOW_RELIABILITY

    # Page attribution mismatch: cited page 1 failed, page 2 supported
    evs_mismatch = [
        VerifierEvidence(page_idx=1, sigma_plus=0.10, sigma_minus=0.10, raw_sigma_plus=0.10, raw_sigma_minus=0.10),
        VerifierEvidence(page_idx=2, sigma_plus=0.95, sigma_minus=0.02, raw_sigma_plus=0.95, raw_sigma_minus=0.02, bbox=BoundingBox(x1=0.2, y1=0.2, x2=0.4, y2=0.4, confidence=0.95)),
    ]
    res_mm = agg.aggregate(claim, evs_mismatch)
    assert res_mm.verdict == Verdict.SUPPORTED
    assert res_mm.provenance.page_attribution_mismatch is True
