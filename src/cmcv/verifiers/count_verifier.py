"""Stage 2 Count Verifier (cnt): Exact Poisson-binomial DP (Eq. 2), NMS, crowding guard, and multi-page convolution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cmcv.cache import compute_dhash, hamming_distance
from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, PageEvidence, VerifierEvidence
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.object_verifier import ObjectVerifier


def nms_boxes(boxes: Sequence[BoundingBox], iou_threshold: float = 0.50) -> list[BoundingBox]:
    """Greedy Non-Maximum Suppression over normalized bounding boxes."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: list[BoundingBox] = []
    for cand in ordered:
        if all(cand.iou(k) <= iou_threshold for k in kept):
            kept.append(cand)
    return kept


def poisson_binomial_pmf(probs: Sequence[float]) -> np.ndarray:
    """Exact Poisson-binomial PMF over {0, 1, ..., |B|} in O(|B|^2) via Eq. 2 DP."""
    n = len(probs)
    dp = np.zeros(n + 1, dtype=np.float64)
    dp[0] = 1.0
    for p_raw in probs:
        p = float(max(0.0, min(1.0, p_raw)))
        dp[1:] = dp[1:] * (1.0 - p) + dp[:-1] * p
        dp[0] = dp[0] * (1.0 - p)
    total = float(np.sum(dp))
    if total > 0.0:
        dp /= total
    return dp


def deduplicate_pages(
    pages: Sequence[PageEvidence],
    phash_hamming_threshold: int = 6,
    cosine_threshold: float = 0.96,
) -> list[PageEvidence]:
    """Deduplicate near-duplicate pages via perceptual dHash & thumbnail cosine similarity."""
    unique: list[PageEvidence] = []
    seen_hashes: list[int] = []
    seen_vecs: list[np.ndarray] = []

    for page in pages:
        img = page.load_image()
        dhash = compute_dhash(img)
        thumb = np.asarray(img.convert("RGB").resize((16, 16)), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(thumb))
        vec = thumb / norm if norm > 1e-12 else thumb

        is_dup = False
        for h_prev, v_prev in zip(seen_hashes, seen_vecs, strict=True):
            if hamming_distance(dhash, h_prev) <= phash_hamming_threshold:
                is_dup = True
                break
            if float(np.dot(vec, v_prev)) >= cosine_threshold:
                is_dup = True
                break

        if not is_dup:
            unique.append(page)
            seen_hashes.append(dhash)
            seen_vecs.append(vec)
    return unique


class CountVerifier(BaseVerifier):
    """Verifies numeric count claims (tau = cnt) via exact Poisson-binomial DP (Eq. 2)."""

    version = "cnt-pb-dp-v1"

    def __init__(
        self,
        object_verifier: ObjectVerifier | None = None,
        nms_iou_threshold: float = 0.50,
        max_calibrated_count: int = 15,
        crowding_iou_threshold: float = 0.60,
        crowding_pair_fraction: float = 0.35,
        default_neg_reliability: float = 0.82,
        phash_hamming_threshold: int = 6,
        cosine_threshold: float = 0.96,
        use_geometry_layer: bool = True,
    ) -> None:
        self.object_verifier = object_verifier or ObjectVerifier()
        self.nms_iou_threshold = nms_iou_threshold
        self.max_calibrated_count = max_calibrated_count
        self.crowding_iou_threshold = crowding_iou_threshold
        self.crowding_pair_fraction = crowding_pair_fraction
        self.default_neg_reliability = default_neg_reliability
        self.phash_hamming_threshold = phash_hamming_threshold
        self.cosine_threshold = cosine_threshold
        self.use_geometry_layer = use_geometry_layer

    def _is_crowded(self, raw_boxes: Sequence[BoundingBox]) -> bool:
        """Detect heavy overlapping box crowding where counts are unreliable."""
        n = len(raw_boxes)
        if n < 2:
            return False
        total_pairs = n * (n - 1) // 2
        crowded_pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                if raw_boxes[i].iou(raw_boxes[j]) >= self.crowding_iou_threshold:
                    crowded_pairs += 1
        return (crowded_pairs / total_pairs) >= self.crowding_pair_fraction

    def verify_page_with_pmf(
        self, claim: AtomicClaim, page: PageEvidence
    ) -> tuple[VerifierEvidence, np.ndarray | None]:
        """Verify count on one page and also return raw Poisson-binomial PMF."""
        n_target = claim.expected_count
        entity = (claim.target_entity or claim.text).strip()
        if n_target is None or n_target < 0 or not entity:
            return self.unjudgeable(page.page_idx, CauseTag.UNJUDGEABLE, self.version), None

        if n_target > self.max_calibrated_count:
            return (
                self.unjudgeable(
                    page.page_idx,
                    CauseTag.CROWDED_OR_OUT_OF_RANGE,
                    self.version,
                    details={"expected_count": n_target, "max_calibrated_count": self.max_calibrated_count},
                ),
                None,
            )

        raw_boxes = self.object_verifier.detect_entity(page, entity)
        if not self.use_geometry_layer:
            # Ablation: no_geometry_layer disables NMS + Poisson-binomial DP and uses coarse count match
            coarse_n = len(raw_boxes)
            s_plus = 0.75 if coarse_n == n_target else 0.15
            s_minus = 0.75 if coarse_n != n_target else 0.10
            ev = VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=s_plus,
                sigma_minus=s_minus,
                raw_sigma_plus=s_plus,
                raw_sigma_minus=s_minus,
                bbox=raw_boxes[0] if raw_boxes else None,
                cause_tag=CauseTag.NONE,
                replacement_value=str(coarse_n),
                replacement_confidence=0.75,
                verifier_version=f"{self.version}-nogeo",
            )
            return ev, None

        if self._is_crowded(raw_boxes):
            return (
                self.unjudgeable(
                    page.page_idx,
                    CauseTag.CROWDED_OR_OUT_OF_RANGE,
                    self.version,
                    details={"crowded": True, "raw_count": len(raw_boxes)},
                ),
                None,
            )

        boxes = nms_boxes(raw_boxes, iou_threshold=self.nms_iou_threshold)
        if len(boxes) > self.max_calibrated_count:
            return (
                self.unjudgeable(
                    page.page_idx,
                    CauseTag.CROWDED_OR_OUT_OF_RANGE,
                    self.version,
                    details={"nms_count": len(boxes), "max_calibrated_count": self.max_calibrated_count},
                ),
                None,
            )

        probs = [b.confidence for b in boxes]
        pmf = poisson_binomial_pmf(probs)
        p_exact = float(pmf[n_target]) if n_target < len(pmf) else 0.0
        argmax_count = int(np.argmax(pmf))
        argmax_prob = float(pmf[argmax_count])

        # Respect page-scope rule for zero-box absence unless page-scoped
        if len(boxes) == 0 and claim.page_scope is None:
            return self.unjudgeable(page.page_idx, CauseTag.UNSCOPED_ABSENCE, self.version), pmf

        rho = self.default_neg_reliability
        sigma_plus = float(max(0.0, min(1.0, p_exact)))
        sigma_minus = float(max(0.0, min(1.0, rho * (1.0 - p_exact))))

        best_bbox = max(boxes, key=lambda b: b.confidence) if boxes else None
        ev = VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=sigma_plus,
            sigma_minus=sigma_minus,
            raw_sigma_plus=sigma_plus,
            raw_sigma_minus=sigma_minus,
            bbox=best_bbox,
            cause_tag=CauseTag.NONE,
            replacement_value=str(argmax_count),
            replacement_confidence=argmax_prob,
            verifier_version=self.version,
            details={
                "nms_count": len(boxes),
                "probs": probs,
                "pmf": [float(x) for x in pmf],
                "argmax_count": argmax_count,
            },
        )
        return ev, pmf

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        ev, _ = self.verify_page_with_pmf(claim, page)
        return ev

    def verify_multipage_total(
        self,
        claim: AtomicClaim,
        pages: Sequence[PageEvidence],
    ) -> VerifierEvidence:
        """Verify a cross-page total count via near-duplicate removal + PMF convolution."""
        n_target = claim.expected_count
        if n_target is None or n_target < 0:
            return self.unjudgeable(pages[0].page_idx if pages else 1, CauseTag.UNJUDGEABLE, self.version)

        deduped = deduplicate_pages(
            pages,
            phash_hamming_threshold=self.phash_hamming_threshold,
            cosine_threshold=self.cosine_threshold,
        )
        if not deduped:
            return self.unjudgeable(1, CauseTag.NOT_FOUND, self.version)

        convolved = np.array([1.0], dtype=np.float64)
        total_probs: list[float] = []
        best_page_idx = deduped[0].page_idx
        best_bbox: BoundingBox | None = None

        for page in deduped:
            ev, pmf = self.verify_page_with_pmf(claim, page)
            if pmf is None:
                return self.unjudgeable(page.page_idx, ev.cause_tag, self.version, details=ev.details)
            convolved = np.convolve(convolved, pmf)
            total_probs.extend(ev.details.get("probs", []))
            if ev.bbox is not None and (best_bbox is None or ev.bbox.confidence > best_bbox.confidence):
                best_bbox = ev.bbox
                best_page_idx = page.page_idx

        p_total = float(convolved[n_target]) if n_target < len(convolved) else 0.0
        argmax_count = int(np.argmax(convolved))
        argmax_prob = float(convolved[argmax_count])
        rho = self.default_neg_reliability
        sigma_plus = float(max(0.0, min(1.0, p_total)))
        sigma_minus = float(max(0.0, min(1.0, rho * (1.0 - p_total))))

        return VerifierEvidence(
            page_idx=best_page_idx,
            sigma_plus=sigma_plus,
            sigma_minus=sigma_minus,
            raw_sigma_plus=sigma_plus,
            raw_sigma_minus=sigma_minus,
            bbox=best_bbox,
            cause_tag=CauseTag.NONE,
            replacement_value=str(argmax_count),
            replacement_confidence=argmax_prob,
            verifier_version=self.version,
            details={
                "dedup_page_count": len(deduped),
                "total_detections": len(total_probs),
                "convolved_pmf": [float(x) for x in convolved],
                "argmax_count": argmax_count,
            },
        )


def _unused_any_type() -> Any:  # pragma: no cover
    return None
