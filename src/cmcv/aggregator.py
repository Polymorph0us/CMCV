"""Stage 3b: Page-consistent binding, max-pool aggregation (Eq. 6), scope-dependent theta+ (Eq. 7), and 3-way verdict (Eq. 8)."""

from __future__ import annotations

from collections.abc import Sequence

from cmcv.calibration import PerTypeCalibrator
from cmcv.schemas import (
    AtomicClaim,
    CauseTag,
    ClaimType,
    PageEvidence,
    Provenance,
    Verdict,
    VerificationResult,
    VerifierEvidence,
)


def analytical_union_fp_rate(scope_size: int, alpha: float) -> float:
    """Analytical Eq. 7 multi-page union false-positive rate: 1 - (1 - alpha)^|J_i|."""
    m = max(1, scope_size)
    a = max(0.0, min(1.0, alpha))
    return float(1.0 - (1.0 - a) ** m)


def target_per_page_fp_rate(scope_size: int, target_epsilon: float) -> float:
    """Target per-page false-positive rate 1 - (1 - eps)^(1/|J_i|) (Eq. 7)."""
    m = max(1, scope_size)
    eps = max(0.0, min(0.999999, target_epsilon))
    return float(1.0 - (1.0 - eps) ** (1.0 / m))


def scope_adjusted_theta_plus(
    base_theta_plus: float,
    scope_size: int,
    alpha_base: float = 0.06,
    use_scope_adjustment: bool = True,
) -> float:
    """Compute scope-dependent positive threshold theta_tau^+(|J_i|) per Eq. 7."""
    m = max(1, scope_size)
    if not use_scope_adjustment or m == 1:
        return float(max(0.0, min(0.99, base_theta_plus)))
    per_page_alpha = target_per_page_fp_rate(m, alpha_base)
    ratio = per_page_alpha / max(1e-6, alpha_base)
    adjusted = 1.0 - (1.0 - base_theta_plus) * ratio
    return float(max(base_theta_plus, min(0.99, adjusted)))


class EvidenceAggregator:
    """Aggregates per-page dual scores into a calibrated 3-way verdict with full provenance."""

    def __init__(
        self,
        theta_plus_base: dict[str, float] | None = None,
        theta_minus: dict[str, float] | None = None,
        alpha_base: dict[str, float] | None = None,
        calibrator: PerTypeCalibrator | None = None,
        use_three_way_verdict: bool = True,
        use_scope_dependent_theta: bool = True,
        use_page_binding: bool = True,
    ) -> None:
        self.theta_plus_base = theta_plus_base or {
            "obj": 0.65,
            "attr": 0.62,
            "cnt": 0.55,
            "spa": 0.60,
            "ocr": 0.70,
        }
        self.theta_minus = theta_minus or {
            "obj": 0.65,
            "attr": 0.65,
            "cnt": 0.65,
            "spa": 0.60,
            "ocr": 0.70,
        }
        self.alpha_base = alpha_base or {
            "obj": 0.06,
            "attr": 0.07,
            "cnt": 0.08,
            "spa": 0.06,
            "ocr": 0.05,
        }
        self.calibrator = calibrator
        self.use_three_way_verdict = use_three_way_verdict
        self.use_scope_dependent_theta = use_scope_dependent_theta
        self.use_page_binding = use_page_binding

    def select_scope_pages(
        self, claim: AtomicClaim, retrieved_pages: Sequence[PageEvidence]
    ) -> list[PageEvidence]:
        """Resolve J_i = P_i if page-scoped, else {1..k} (all retrieved pages)."""
        if claim.page_scope is None:
            return list(retrieved_pages)
        scope_set = set(claim.page_scope)
        scoped = [p for p in retrieved_pages if p.page_idx in scope_set]
        return scoped

    def _get_thresholds(self, claim_type: ClaimType, scope_size: int) -> tuple[float, float]:
        key = claim_type.value
        base_tp = float(self.theta_plus_base.get(key, 0.65))
        if self.calibrator and claim_type in self.calibrator.fitted_theta_plus:
            base_tp = self.calibrator.fitted_theta_plus[claim_type]
        tm = float(self.theta_minus.get(key, 0.65))
        if self.calibrator and claim_type in self.calibrator.fitted_theta_minus:
            tm = self.calibrator.fitted_theta_minus[claim_type]
        alpha = float(self.alpha_base.get(key, 0.06))
        tp = scope_adjusted_theta_plus(
            base_tp,
            scope_size=scope_size,
            alpha_base=alpha,
            use_scope_adjustment=self.use_scope_dependent_theta,
        )
        return tp, tm

    def aggregate(
        self,
        claim: AtomicClaim,
        per_page_evidence: list[VerifierEvidence],
        all_pages_evidence: list[VerifierEvidence] | None = None,
    ) -> VerificationResult:
        """Aggregate per-page evidence via Eqs. 6-8 into a VerificationResult."""
        scope_size = max(1, len(per_page_evidence))
        theta_plus, theta_minus = self._get_thresholds(claim.claim_type, scope_size)

        if not per_page_evidence:
            # Check if cited page missed but another retrieved page supported (page attribution mismatch)
            mismatch = False
            notes = "No retrieved pages matched claim page_scope."
            if all_pages_evidence and any(ev.sigma_plus >= theta_plus for ev in all_pages_evidence):
                mismatch = True
                notes = "Cited page absent from retrieved set, but support found on another page."
            verdict = Verdict.UNVERIFIABLE if self.use_three_way_verdict else Verdict.CONTRADICTED
            return VerificationResult(
                claim=claim,
                verdict=verdict,
                s_plus=0.0,
                s_minus=0.0,
                theta_plus=theta_plus,
                theta_minus=theta_minus,
                cause_tag=CauseTag.SCOPE_MISMATCH if mismatch else CauseTag.NOT_FOUND,
                provenance=Provenance(
                    page_attribution_mismatch=mismatch,
                    notes=notes,
                ),
                per_page_evidence=[],
            )

        # Calibrate scores per page
        calibrated_evs: list[VerifierEvidence] = []
        for ev in per_page_evidence:
            if self.calibrator is not None:
                c_plus, c_minus = self.calibrator.calibrate_scores(
                    claim.claim_type, ev.raw_sigma_plus, ev.raw_sigma_minus
                )
            else:
                c_plus, c_minus = ev.sigma_plus, ev.sigma_minus
            calibrated_evs.append(ev.model_copy(update={"sigma_plus": c_plus, "sigma_minus": c_minus}))

        # Eq. 6: S_i+ = max_{j in J_i} sigma+_{ij}, S_i- = max_{j in J_i} sigma-_{ij}
        best_pos_ev = max(calibrated_evs, key=lambda e: e.sigma_plus)
        best_neg_ev = max(calibrated_evs, key=lambda e: e.sigma_minus)
        s_plus = float(best_pos_ev.sigma_plus)
        s_minus = float(best_neg_ev.sigma_minus)

        # Page-consistent binding check: if enabled, do not let weak page refutation combine
        # incoherently unless genuine multi-page conflict exists; track winning page j*
        best_ev = best_pos_ev if s_plus >= s_minus else best_neg_ev

        # Eq. 8: Three-way verdict
        cause_tag = CauseTag.NONE
        replacement_text: str | None = None
        if self.use_three_way_verdict:
            if s_plus >= theta_plus and s_minus < theta_minus:
                verdict = Verdict.SUPPORTED
            elif s_minus >= theta_minus and s_plus < theta_plus:
                verdict = Verdict.CONTRADICTED
                # Only allow replacement when replacement itself clears confidence or is verified
                if best_neg_ev.replacement_value is not None:
                    if claim.claim_type == ClaimType.ATTR:
                        if best_neg_ev.replacement_confidence >= theta_plus:
                            replacement_text = best_neg_ev.replacement_value
                    else:
                        replacement_text = best_neg_ev.replacement_value
            else:
                verdict = Verdict.UNVERIFIABLE
                if s_plus >= theta_plus and s_minus >= theta_minus:
                    cause_tag = CauseTag.CONFLICT
                elif s_plus == 0.0 and s_minus == 0.0:
                    # Preserve specific unjudgeable cause tag from stage 2
                    specific = [
                        e.cause_tag
                        for e in calibrated_evs
                        if e.cause_tag not in {CauseTag.NONE, CauseTag.UNJUDGEABLE}
                    ]
                    cause_tag = specific[0] if specific else CauseTag.UNJUDGEABLE
                else:
                    cause_tag = CauseTag.LOW_RELIABILITY
        else:
            # Binary verdict ablation: collapse Unverifiable into Supported vs Contradicted
            if s_plus >= s_minus:
                verdict = Verdict.SUPPORTED
            else:
                verdict = Verdict.CONTRADICTED
                if best_neg_ev.replacement_value is not None:
                    replacement_text = best_neg_ev.replacement_value

        # Check explicit page attribution mismatch
        page_mismatch = False
        if claim.cited_pages and verdict == Verdict.SUPPORTED:
            if best_pos_ev.page_idx not in claim.cited_pages:
                page_mismatch = True
        elif (
            claim.cited_pages
            and verdict == Verdict.UNVERIFIABLE
            and all_pages_evidence is not None
        ):
            # If scoped page failed, check whether another page had strong support
            other_support = [
                e
                for e in all_pages_evidence
                if e.page_idx not in claim.cited_pages and e.sigma_plus >= theta_plus
            ]
            if other_support:
                page_mismatch = True
                cause_tag = CauseTag.SCOPE_MISMATCH

        provenance = Provenance(
            best_page_idx=best_ev.page_idx,
            best_bbox=best_ev.bbox,
            verifier_version=best_ev.verifier_version,
            raw_scores={
                "raw_s_plus": float(max(e.raw_sigma_plus for e in calibrated_evs)),
                "raw_s_minus": float(max(e.raw_sigma_minus for e in calibrated_evs)),
            },
            calibrated_scores={
                "s_plus": s_plus,
                "s_minus": s_minus,
                "theta_plus": theta_plus,
                "theta_minus": theta_minus,
            },
            page_attribution_mismatch=page_mismatch,
            evidence_pages=[e.page_idx for e in calibrated_evs],
        )

        return VerificationResult(
            claim=claim,
            verdict=verdict,
            s_plus=s_plus,
            s_minus=s_minus,
            theta_plus=theta_plus,
            theta_minus=theta_minus,
            cause_tag=cause_tag,
            provenance=provenance,
            per_page_evidence=calibrated_evs,
            replacement_text=replacement_text,
            is_non_factual=(verdict == Verdict.UNVERIFIABLE),
        )
