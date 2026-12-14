"""Stage 2 base verifier interface enforcing (sigma_plus, sigma_minus) in [0, 1]^2."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cmcv.schemas import AtomicClaim, CauseTag, PageEvidence, VerifierEvidence


class BaseVerifier(ABC):
    """Abstract typed verifier returning calibrated/raw dual scores (sigma+, sigma-).

    Invariant: Whenever a verifier cannot judge (missing anchor, quality degradation,
    non-exclusive attribute, crowding/range overflow, near-tie geometry, etc.), it MUST
    return (0.0, 0.0) with an explicit CauseTag.
    """

    version: str = "1.0.0"

    @abstractmethod
    def verify_page(
        self,
        claim: AtomicClaim,
        page: PageEvidence,
    ) -> VerifierEvidence:
        """Verify `claim` against a single `page` and return dual scores."""

    def verify_pages(
        self,
        claim: AtomicClaim,
        pages: list[PageEvidence],
    ) -> list[VerifierEvidence]:
        """Verify `claim` across candidate pages J_i."""
        return [self.verify_page(claim, p) for p in pages]

    @staticmethod
    def unjudgeable(
        page_idx: int,
        cause_tag: CauseTag = CauseTag.UNJUDGEABLE,
        verifier_version: str = "1.0.0",
        details: dict | None = None,
    ) -> VerifierEvidence:
        """Return canonical (0.0, 0.0) unjudgeable evidence."""
        return VerifierEvidence(
            page_idx=page_idx,
            sigma_plus=0.0,
            sigma_minus=0.0,
            raw_sigma_plus=0.0,
            raw_sigma_minus=0.0,
            cause_tag=cause_tag,
            verifier_version=verifier_version,
            details=details or {},
        )
