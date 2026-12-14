"""Stage 2 Spatial Verifier (spa): Same-page grounding guard + directional margin & IoA (Eq. 3)."""

from __future__ import annotations

from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, PageEvidence, VerifierEvidence
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.object_verifier import ObjectVerifier

OPPOSITE_RELATIONS: dict[str, str] = {
    "left-of": "right-of",
    "right-of": "left-of",
    "above": "below",
    "below": "above",
}


def compute_spatial_margin(b1: BoundingBox, b2: BoundingBox, relation: str, scale_d: float = 1.0) -> float | None:
    """Compute signed spatial margin m_r(b1, b2) per Eq. 3, or None if non-image-frame."""
    rel = relation.lower().strip()
    c1x, c1y = b1.center
    c2x, c2y = b2.center
    denom = max(1e-6, scale_d)

    if rel == "left-of":
        return (c2x - c1x) / denom
    if rel == "right-of":
        return (c1x - c2x) / denom
    if rel == "above":
        # Normalized image y increases downward
        return (c2y - c1y) / denom
    if rel == "below":
        return (c1y - c2y) / denom
    if rel == "inside":
        return 2.0 * b1.ioa(b2) - 1.0
    return None


class SpatialVerifier(BaseVerifier):
    """Verifies binary spatial relations (tau = spa) strictly on same-page entities (Eq. 3)."""

    version = "spa-geom-v1"

    def __init__(
        self,
        object_verifier: ObjectVerifier | None = None,
        gamma_g: float = 0.50,
        mu: float = 0.08,
        use_geometry_layer: bool = True,
    ) -> None:
        self.object_verifier = object_verifier or ObjectVerifier()
        self.gamma_g = gamma_g
        self.mu = mu
        self.use_geometry_layer = use_geometry_layer

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        e1 = claim.target_entity.strip()
        e2 = claim.secondary_entity.strip()
        rel = claim.relation.strip().lower()
        if not e1 or not e2 or not rel:
            return self.unjudgeable(page.page_idx, CauseTag.AMBIGUOUS_GEOMETRY, self.version)

        boxes1 = self.object_verifier.detect_entity(page, e1)
        boxes2 = self.object_verifier.detect_entity(page, e2)
        if not boxes1 or not boxes2:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.NOT_FOUND,
                self.version,
                details={"found_e1": len(boxes1), "found_e2": len(boxes2)},
            )

        b1 = max(boxes1, key=lambda b: b.confidence)
        b2 = max(boxes2, key=lambda b: b.confidence)
        g1 = float(b1.confidence)
        g2 = float(b2.confidence)

        # Same-page grounding guard: g1 >= gamma_g and g2 >= gamma_g
        if g1 < self.gamma_g or g2 < self.gamma_g:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.LOW_RELIABILITY,
                self.version,
                details={"g1": g1, "g2": g2, "gamma_g": self.gamma_g},
            )

        g = min(g1, g2)
        if not self.use_geometry_layer:
            # Ablation: no_geometry_layer replaces geometric margin/dead-zone with coarse co-presence
            return VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=g,
                sigma_minus=0.0,
                raw_sigma_plus=g,
                raw_sigma_minus=0.0,
                bbox=b1,
                secondary_bbox=b2,
                cause_tag=CauseTag.NONE,
                verifier_version=f"{self.version}-nogeo",
            )

        margin = compute_spatial_margin(b1, b2, rel, scale_d=1.0)
        if margin is None:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.AMBIGUOUS_GEOMETRY,
                self.version,
                details={"relation": rel, "reason": "non_image_frame_relation"},
            )

        # Dead zone |m_r| < mu returns (0.0, 0.0)
        if abs(margin) < self.mu:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.AMBIGUOUS_GEOMETRY,
                self.version,
                details={"margin": margin, "mu": self.mu, "g1": g1, "g2": g2},
            )

        sigma_plus = g if margin >= self.mu else 0.0
        sigma_minus = g if margin <= -self.mu else 0.0
        replacement = OPPOSITE_RELATIONS.get(rel) if sigma_minus > 0.0 else None

        return VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=sigma_plus,
            sigma_minus=sigma_minus,
            raw_sigma_plus=sigma_plus,
            raw_sigma_minus=sigma_minus,
            bbox=b1,
            secondary_bbox=b2,
            cause_tag=CauseTag.NONE,
            replacement_value=replacement,
            replacement_confidence=sigma_minus,
            verifier_version=self.version,
            details={"margin": margin, "mu": self.mu, "g1": g1, "g2": g2},
        )
