"""Exact mathematical unit tests for Stage 2 verifiers (Eqs. 2-5) and (0, 0) unjudgeable semantics."""

import math

import numpy as np
from PIL import Image, ImageDraw

from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, ClaimType, OCRToken, PageEvidence
from cmcv.verifiers.attribute_verifier import AttributeVerifier, mutually_exclusive_softmax
from cmcv.verifiers.count_verifier import CountVerifier, nms_boxes, poisson_binomial_pmf
from cmcv.verifiers.object_verifier import ObjectVerifier
from cmcv.verifiers.ocr_verifier import (
    OCRVerifier,
    normalize_ocr_text,
    parse_scaled_number,
    within_numeric_tolerance,
)
from cmcv.verifiers.spatial_verifier import SpatialVerifier, compute_spatial_margin


class _MockDetector:
    def __init__(self, mapping: dict[tuple[int, str], list[BoundingBox]]) -> None:
        self.mapping = mapping

    def detect(self, page: PageEvidence, entity_query: str) -> list[BoundingBox]:
        return list(self.mapping.get((page.page_idx, entity_query.lower().strip()), []))


class _MockOCR:
    def __init__(self, tokens_by_page: dict[int, list[OCRToken]]) -> None:
        self.tokens_by_page = tokens_by_page

    def recognize(self, page: PageEvidence) -> list[OCRToken]:
        return list(self.tokens_by_page.get(page.page_idx, []))


def _blank_page(page_idx: int = 1, size: tuple[int, int] = (256, 256)) -> PageEvidence:
    img = Image.new("RGB", size, (255, 255, 255))
    # Draw crisp high-contrast corner border ticks so page passes sharpness/blur quality checks
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, size[0] - 5, size[1] - 5), outline=(40, 40, 40), width=2)
    return PageEvidence(
        page_id=f"p{page_idx}",
        page_idx=page_idx,
        image=img,
    )


def test_poisson_binomial_dp_exact_eq2() -> None:
    probs = [0.9, 0.8, 0.2]
    pmf = poisson_binomial_pmf(probs)
    # Exact analytical probabilities for 3 independent Bernoullis
    p0 = 0.1 * 0.2 * 0.8
    p1 = 0.9 * 0.2 * 0.8 + 0.1 * 0.8 * 0.8 + 0.1 * 0.2 * 0.2
    p2 = 0.9 * 0.8 * 0.8 + 0.9 * 0.2 * 0.2 + 0.1 * 0.8 * 0.2
    p3 = 0.9 * 0.8 * 0.2
    assert math.isclose(pmf[0], p0, abs_tol=1e-9)
    assert math.isclose(pmf[1], p1, abs_tol=1e-9)
    assert math.isclose(pmf[2], p2, abs_tol=1e-9)
    assert math.isclose(pmf[3], p3, abs_tol=1e-9)
    assert math.isclose(float(np.sum(pmf)), 1.0, abs_tol=1e-9)


def test_count_verifier_nms_crowding_and_multipage_convolution() -> None:
    b1 = BoundingBox(x1=0.1, y1=0.1, x2=0.3, y2=0.3, confidence=0.9)
    b2 = BoundingBox(x1=0.11, y1=0.11, x2=0.31, y2=0.31, confidence=0.85)  # overlaps b1 heavily
    kept = nms_boxes([b1, b2], iou_threshold=0.5)
    assert len(kept) == 1

    # Crowding guard returns (0, 0)
    crowded_det = _MockDetector({(1, "bar"): [b1, b2, BoundingBox(x1=0.12, y1=0.12, x2=0.32, y2=0.32, confidence=0.8)]})
    cnt_ver = CountVerifier(object_verifier=ObjectVerifier(detector=crowded_det))
    claim = AtomicClaim(claim_id="c1", text="3 bar", quote="3", claim_type=ClaimType.CNT, span=(0, 1), target_entity="bar", expected_count=3)
    ev = cnt_ver.verify_page(claim, _blank_page(1))
    assert (ev.sigma_plus, ev.sigma_minus) == (0.0, 0.0)
    assert ev.cause_tag == CauseTag.CROWDED_OR_OUT_OF_RANGE

    # Multi-page dedup & convolution
    det = _MockDetector(
        {
            (1, "bar"): [BoundingBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2, confidence=0.9)],
            (2, "bar"): [BoundingBox(x1=0.5, y1=0.5, x2=0.6, y2=0.6, confidence=0.9)],
        }
    )
    # Give page 1 and page 2 distinct visuals so dedup keeps both
    p1 = PageEvidence(page_id="p1", page_idx=1, image=Image.new("RGB", (200, 200), (255, 255, 255)))
    img2 = Image.new("RGB", (200, 200), (255, 255, 255))
    img2.paste((20, 40, 200), (20, 20, 160, 160))
    p2 = PageEvidence(page_id="p2", page_idx=2, image=img2)
    cnt_multi = CountVerifier(object_verifier=ObjectVerifier(detector=det))
    claim_2 = AtomicClaim(claim_id="c2", text="2 bar", quote="2", claim_type=ClaimType.CNT, span=(0, 1), target_entity="bar", expected_count=2)
    ev_multi = cnt_multi.verify_multipage_total(claim_2, [p1, p2])
    assert math.isclose(ev_multi.sigma_plus, 0.81, abs_tol=1e-6)


def test_object_verifier_page_scope_absence_rule() -> None:
    det = _MockDetector({})
    obj_ver = ObjectVerifier(detector=det, default_neg_reliability=0.85)
    p1 = _blank_page(1)

    unscoped = AtomicClaim(claim_id="c1", text="dog", quote="dog", claim_type=ClaimType.OBJ, span=(0, 3), target_entity="dog", page_scope=None)
    ev_un = obj_ver.verify_page(unscoped, p1)
    assert (ev_un.sigma_plus, ev_un.sigma_minus) == (0.0, 0.0)
    assert ev_un.cause_tag == CauseTag.UNSCOPED_ABSENCE

    scoped = unscoped.model_copy(update={"page_scope": [1]})
    ev_sc = obj_ver.verify_page(scoped, p1)
    assert ev_sc.sigma_plus == 0.0
    assert math.isclose(ev_sc.sigma_minus, 0.85, abs_tol=1e-6)


def test_spatial_verifier_eq3_margins_ioa_and_deadzone() -> None:
    b_left = BoundingBox(x1=0.1, y1=0.3, x2=0.3, y2=0.6, confidence=0.9)
    b_right = BoundingBox(x1=0.6, y1=0.3, x2=0.8, y2=0.6, confidence=0.8)
    assert math.isclose(compute_spatial_margin(b_left, b_right, "left-of") or 0.0, 0.5, abs_tol=1e-6)

    # Containment IoA: b_inner completely inside b_outer -> IoA = 1.0 -> margin = +1.0
    b_inner = BoundingBox(x1=0.2, y1=0.2, x2=0.4, y2=0.4, confidence=0.9)
    b_outer = BoundingBox(x1=0.1, y1=0.1, x2=0.6, y2=0.6, confidence=0.85)
    assert math.isclose(compute_spatial_margin(b_inner, b_outer, "inside") or 0.0, 1.0, abs_tol=1e-6)

    # Dead zone near-tie returns (0, 0)
    b_a = BoundingBox(x1=0.40, y1=0.4, x2=0.50, y2=0.5, confidence=0.9)
    b_b = BoundingBox(x1=0.43, y1=0.4, x2=0.53, y2=0.5, confidence=0.9)
    det = _MockDetector({(1, "a"): [b_a], (1, "b"): [b_b]})
    spa = SpatialVerifier(object_verifier=ObjectVerifier(detector=det), gamma_g=0.5, mu=0.08)
    claim = AtomicClaim(
        claim_id="s1",
        text="a left-of b",
        quote="a is left of b",
        claim_type=ClaimType.SPA,
        span=(0, 14),
        target_entity="a",
        secondary_entity="b",
        relation="left-of",
    )
    ev_tie = spa.verify_page(claim, _blank_page(1))
    assert (ev_tie.sigma_plus, ev_tie.sigma_minus) == (0.0, 0.0)
    assert ev_tie.cause_tag == CauseTag.AMBIGUOUS_GEOMETRY

    # Low grounding guard returns (0, 0)
    b_low = BoundingBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2, confidence=0.35)
    det_low = _MockDetector({(1, "a"): [b_low], (1, "b"): [b_right]})
    spa_low = SpatialVerifier(object_verifier=ObjectVerifier(detector=det_low, box_threshold=0.2), gamma_g=0.5, mu=0.08)
    ev_low = spa_low.verify_page(claim, _blank_page(1))
    assert (ev_low.sigma_plus, ev_low.sigma_minus) == (0.0, 0.0)
    assert ev_low.cause_tag == CauseTag.LOW_RELIABILITY


def test_attribute_verifier_eq4_softmax_and_non_exclusive() -> None:
    s_hat, alts = mutually_exclusive_softmax({"blue": 0.9, "red": 0.1, "green": 0.1}, "blue", ["red", "green"], kappa=10.0)
    assert s_hat > 0.99
    assert alts["red"] < 0.01

    attr_ver = AttributeVerifier()
    non_ex = AtomicClaim(
        claim_id="a1",
        text="building is modern",
        quote="modern",
        claim_type=ClaimType.ATTR,
        span=(0, 6),
        target_entity="building",
        attribute="modern",
    )
    ev = attr_ver.verify_page(non_ex, _blank_page(1))
    assert (ev.sigma_plus, ev.sigma_minus) == (0.0, 0.0)
    assert ev.cause_tag == CauseTag.NON_EXCLUSIVE


def test_ocr_verifier_eq5_nfkc_scales_and_anchor_missing() -> None:
    assert normalize_ocr_text("  Ｒｅｖｅｎｕｅ:  $12.5M ") == "revenue $12.5m"
    val, unit = parse_scaled_number("$12.5M") or (0.0, "")
    assert math.isclose(val, 12_500_000.0)
    assert unit == "m"

    assert within_numeric_tolerance(4.502, 4.5, is_approximate=False, exact_eps_abs=0.005, exact_eps_rel=0.005)
    assert not within_numeric_tolerance(4.6, 4.5, is_approximate=False, exact_eps_abs=0.005, exact_eps_rel=0.005)
    assert within_numeric_tolerance(4.6, 4.5, is_approximate=True, approx_eps_abs=0.5, approx_eps_rel=0.10)

    tokens = {
        1: [
            OCRToken(text="2023", confidence=0.95, bbox=BoundingBox(x1=0.1, y1=0.8, x2=0.2, y2=0.85)),
            OCRToken(text="4.5", confidence=0.95, bbox=BoundingBox(x1=0.25, y1=0.8, x2=0.32, y2=0.85)),
        ]
    }
    ocr_ver = OCRVerifier(ocr_backend=_MockOCR(tokens))
    missing_anchor = AtomicClaim(
        claim_id="o1",
        text="Tax: 4.0",
        quote="Tax is 4.0",
        claim_type=ClaimType.OCR,
        span=(0, 10),
        ocr_anchor="Tax",
        ocr_value="4.0",
    )
    ev_miss = ocr_ver.verify_page(missing_anchor, _blank_page(1))
    assert (ev_miss.sigma_plus, ev_miss.sigma_minus) == (0.0, 0.0)
    assert ev_miss.cause_tag == CauseTag.ANCHOR_MISSING
