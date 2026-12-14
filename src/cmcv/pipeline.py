"""End-to-end Algorithm 1 CMCV orchestrator with per-stage latency profiling and ablation switches."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from cmcv.aggregator import EvidenceAggregator
from cmcv.cache import PageCache
from cmcv.calibration import PerTypeCalibrator
from cmcv.config import load_config
from cmcv.decomposer import BaseDecomposer, RuleBasedDecomposer
from cmcv.generator import BaseGenerator
from cmcv.mitigator import SpanMitigator
from cmcv.retriever import BaseRetriever, LocalPatchRetriever
from cmcv.schemas import (
    AtomicClaim,
    ClaimType,
    LedgerEntry,
    PageEvidence,
    TurnResult,
    Verdict,
    VerificationResult,
    VerifierEvidence,
)
from cmcv.verifiers.attribute_verifier import AttributeVerifier
from cmcv.verifiers.count_verifier import CountVerifier
from cmcv.verifiers.object_verifier import ObjectVerifier
from cmcv.verifiers.ocr_verifier import OCRVerifier
from cmcv.verifiers.spatial_verifier import SpatialVerifier


class CMCVPipeline:
    """Implements Algorithm 1: Retrieve -> Generate -> Decompose -> Verify -> Aggregate -> Mitigate -> Re-verify."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        ablation_name: str | None = None,
        retriever: BaseRetriever | None = None,
        generator: BaseGenerator | None = None,
        decomposer: BaseDecomposer | None = None,
        calibrator: PerTypeCalibrator | None = None,
        cache: PageCache | None = None,
    ) -> None:
        self.config = config or load_config(ablation_name=ablation_name)
        self.ablation_name = ablation_name or "full_cmcv"

        cache_cfg = self.config.get("cache", {})
        self.cache = cache or PageCache(
            db_path=cache_cfg.get("db_path", ":memory:"),
            enabled=bool(cache_cfg.get("enabled", True)),
        )

        self.retriever: BaseRetriever = retriever or LocalPatchRetriever()
        self.generator = generator

        dec_cfg = self.config.get("decomposer", {})
        self.decomposer: BaseDecomposer = decomposer or RuleBasedDecomposer(
            fuzzy_threshold=float(dec_cfg.get("fuzzy_align_threshold", 0.85))
        )

        # Build Stage 2 typed verifiers
        ver_cfg = self.config.get("verifiers", {})
        obj_cfg = ver_cfg.get("object", {})
        cnt_cfg = ver_cfg.get("count", {})
        spa_cfg = ver_cfg.get("spatial", {})
        attr_cfg = ver_cfg.get("attribute", {})
        ocr_cfg = ver_cfg.get("ocr", {})
        ret_cfg = self.config.get("retrieval", {})

        self.object_verifier = ObjectVerifier(
            cache=self.cache,
            box_threshold=float(obj_cfg.get("box_threshold", 0.30)),
            default_neg_reliability=float(obj_cfg.get("default_neg_reliability", 0.85)),
            min_resolution_px=int(obj_cfg.get("min_resolution_px", 128)),
            blur_laplacian_threshold=float(obj_cfg.get("blur_laplacian_threshold", 25.0)),
        )
        self.count_verifier = CountVerifier(
            object_verifier=self.object_verifier,
            nms_iou_threshold=float(cnt_cfg.get("nms_iou_threshold", 0.50)),
            max_calibrated_count=int(cnt_cfg.get("max_calibrated_count", 15)),
            crowding_iou_threshold=float(cnt_cfg.get("crowding_iou_threshold", 0.60)),
            crowding_pair_fraction=float(cnt_cfg.get("crowding_pair_fraction", 0.35)),
            default_neg_reliability=float(cnt_cfg.get("default_neg_reliability", 0.82)),
            phash_hamming_threshold=int(ret_cfg.get("dedup_phash_hamming_threshold", 6)),
            cosine_threshold=float(ret_cfg.get("dedup_cosine_threshold", 0.96)),
            use_geometry_layer=bool(spa_cfg.get("use_geometry_layer", True)),
        )
        self.spatial_verifier = SpatialVerifier(
            object_verifier=self.object_verifier,
            gamma_g=float(spa_cfg.get("gamma_g", 0.50)),
            mu=float(spa_cfg.get("mu", 0.08)),
            use_geometry_layer=bool(spa_cfg.get("use_geometry_layer", True)),
        )
        self.attribute_verifier = AttributeVerifier(
            object_verifier=self.object_verifier,
            kappa=float(attr_cfg.get("kappa", 12.0)),
            gamma_g=float(attr_cfg.get("gamma_g", 0.45)),
            non_exclusive_attributes=set(attr_cfg.get("non_exclusive_attributes", [])),
        )
        self.ocr_verifier = OCRVerifier(
            cache=self.cache,
            anchor_match_threshold=float(ocr_cfg.get("anchor_match_threshold", 0.65)),
            exact_eps_abs=float(ocr_cfg.get("exact_eps_abs", 0.005)),
            exact_eps_rel=float(ocr_cfg.get("exact_eps_rel", 0.005)),
            approx_eps_abs=float(ocr_cfg.get("approx_eps_abs", 0.5)),
            approx_eps_rel=float(ocr_cfg.get("approx_eps_rel", 0.10)),
            allow_negative_without_anchor=bool(ocr_cfg.get("allow_negative_without_anchor", False)),
        )

        # Stage 3 aggregator & ablation switches
        agg_cfg = self.config.get("aggregator", {})
        self.use_typed_routing = bool(agg_cfg.get("use_typed_routing", True))
        self.use_page_binding = bool(agg_cfg.get("use_page_binding", True))
        self.aggregator = EvidenceAggregator(
            theta_plus_base=agg_cfg.get("theta_plus_base"),
            theta_minus=agg_cfg.get("theta_minus"),
            alpha_base=agg_cfg.get("alpha_base"),
            calibrator=calibrator,
            use_three_way_verdict=bool(agg_cfg.get("use_three_way_verdict", True)),
            use_scope_dependent_theta=bool(agg_cfg.get("use_scope_dependent_theta", True)),
            use_page_binding=self.use_page_binding,
        )

        # Stage 4 mitigator
        mit_cfg = self.config.get("mitigator", {})
        self.run_reverification = bool(mit_cfg.get("run_reverification", True))
        self.mitigator = SpanMitigator(
            unverifiable_policy=str(mit_cfg.get("unverifiable_policy", "hedge")),
            use_verified_only_history=bool(mit_cfg.get("use_verified_only_history", True)),
            hedge_prefix=str(mit_cfg.get("hedge_prefix", "[unverified: ")),
            hedge_suffix=str(mit_cfg.get("hedge_suffix", "]")),
        )

        self.top_k = int(ret_cfg.get("top_k", 5))
        self.history: list[tuple[str, str]] = []
        self.ledger: list[LedgerEntry] = []
        self._turn_idx = 0

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path | None = None,
        ablation_name: str | None = None,
        **kwargs: Any,
    ) -> CMCVPipeline:
        cfg = load_config(config_path=config_path, ablation_name=ablation_name)
        return cls(config=cfg, ablation_name=ablation_name, **kwargs)

    def reset_dialogue(self) -> None:
        self.history = []
        self.ledger = []
        self._turn_idx = 0

    def index_pages(self, pages: list[PageEvidence]) -> None:
        self.retriever.index_pages(pages)

    def warm_cache(self, pages: list[PageEvidence], entity_queries: list[str] | None = None) -> None:
        """Index-time cache warming for OCR tokens and Grounding DINO / CPU boxes."""
        for page in pages:
            self.ocr_verifier.extract_tokens(page)
            for q in entity_queries or []:
                self.object_verifier.detect_entity(page, q)

    def _verify_claim_across_pages(
        self,
        claim: AtomicClaim,
        pages: list[PageEvidence],
    ) -> list[VerifierEvidence]:
        if not pages:
            return []

        # Ablation: no_typed_routing routes all claims through generic object/attribute confidence
        if not self.use_typed_routing:
            evs: list[VerifierEvidence] = []
            for p in pages:
                if claim.attribute and claim.target_entity:
                    evs.append(self.attribute_verifier.verify_page(claim, p))
                else:
                    evs.append(self.object_verifier.verify_page(claim, p))
            return evs

        # Ablation: no_page_binding allows cross-page mixing for spa/cnt/ocr/attr
        if not self.use_page_binding and claim.claim_type == ClaimType.SPA and len(pages) > 1:
            from cmcv.verifiers.spatial_verifier import OPPOSITE_RELATIONS, compute_spatial_margin

            all_b1 = [
                b for p in pages for b in self.object_verifier.detect_entity(p, claim.target_entity)
            ]
            all_b2 = [
                b
                for p in pages
                for b in self.object_verifier.detect_entity(p, claim.secondary_entity)
            ]
            if all_b1 and all_b2:
                b1 = max(all_b1, key=lambda b: b.confidence)
                b2 = max(all_b2, key=lambda b: b.confidence)
                margin = compute_spatial_margin(b1, b2, claim.relation)
                g = min(b1.confidence, b2.confidence)
                if margin is not None and abs(margin) >= self.spatial_verifier.mu:
                    sp = g if margin >= self.spatial_verifier.mu else 0.0
                    sm = g if margin <= -self.spatial_verifier.mu else 0.0
                    return [
                        VerifierEvidence(
                            page_idx=b1.page_idx,
                            sigma_plus=sp,
                            sigma_minus=sm,
                            raw_sigma_plus=sp,
                            raw_sigma_minus=sm,
                            bbox=b1,
                            secondary_bbox=b2,
                            replacement_value=OPPOSITE_RELATIONS.get(claim.relation) if sm > 0 else None,
                            replacement_confidence=sm,
                            verifier_version="spa-unbound",
                        )
                    ]

        if claim.claim_type == ClaimType.OBJ:
            return self.object_verifier.verify_pages(claim, pages)
        if claim.claim_type == ClaimType.CNT:
            if claim.metadata.get("is_multipage_total"):
                return [self.count_verifier.verify_multipage_total(claim, pages)]
            return self.count_verifier.verify_pages(claim, pages)
        if claim.claim_type == ClaimType.SPA:
            return self.spatial_verifier.verify_pages(claim, pages)
        if claim.claim_type == ClaimType.ATTR:
            return self.attribute_verifier.verify_pages(claim, pages)
        if claim.claim_type == ClaimType.OCR:
            return self.ocr_verifier.verify_pages(claim, pages)
        return self.object_verifier.verify_pages(claim, pages)

    def verify_draft(
        self,
        draft_response: str,
        evidence_pages: list[PageEvidence],
    ) -> tuple[list[AtomicClaim], list[VerificationResult], dict[str, float]]:
        """Run Stages 1-3 on a draft response against `evidence_pages`."""
        latencies: dict[str, float] = {}

        t0 = time.perf_counter()
        max_p = max((p.page_idx for p in evidence_pages), default=None)
        claims = self.decomposer.decompose(draft_response, max_pages=max_p)
        latencies["stage1_decompose_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        per_claim_scoped: list[tuple[AtomicClaim, list[VerifierEvidence], list[VerifierEvidence] | None]] = []
        for claim in claims:
            scoped_pages = self.aggregator.select_scope_pages(claim, evidence_pages)
            evs = self._verify_claim_across_pages(claim, scoped_pages)
            all_evs: list[VerifierEvidence] | None = None
            if claim.cited_pages and not any(e.sigma_plus > 0 for e in evs):
                other_pages = [p for p in evidence_pages if p.page_idx not in set(claim.cited_pages)]
                if other_pages:
                    all_evs = self._verify_claim_across_pages(claim, other_pages)
            per_claim_scoped.append((claim, evs, all_evs))
        latencies["stage2_verify_ms"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        results = [
            self.aggregator.aggregate(claim, evs, all_pages_evidence=all_evs)
            for claim, evs, all_evs in per_claim_scoped
        ]
        latencies["stage3_aggregate_ms"] = (time.perf_counter() - t2) * 1000.0
        return claims, results, latencies

    def run_turn(
        self,
        query: str,
        evidence_pages: list[PageEvidence] | None = None,
        draft_response: str | None = None,
    ) -> TurnResult:
        """Execute Algorithm 1 for one conversation turn."""
        self._turn_idx += 1
        latencies: dict[str, float] = {}

        # Step 1: Build retrieval query (excluding non-factual hedges) and retrieve top-k pages
        t_ret = time.perf_counter()
        retrieval_query = self.mitigator.build_retrieval_query(query, self.history)
        if evidence_pages is not None:
            pages = list(evidence_pages)
        else:
            pages = self.retriever.retrieve(retrieval_query, top_k=self.top_k)
        latencies["retrieve_ms"] = (time.perf_counter() - t_ret) * 1000.0

        # Step 2: Generate draft y_t (unless explicitly supplied)
        t_gen = time.perf_counter()
        if draft_response is None:
            if self.generator is None:
                raise ValueError("CMCVPipeline requires either `generator` or explicit `draft_response`.")
            draft = self.generator.generate(query, pages, history=self.history)
        else:
            draft = draft_response
        latencies["generate_ms"] = (time.perf_counter() - t_gen) * 1000.0

        # Steps 3-4: Stages 1-3 (Decompose, Verify, Calibrate & Aggregate)
        claims, results, ver_lat = self.verify_draft(draft, pages)
        latencies.update(ver_lat)

        # Step 4b: Stage 4 (Right-to-left template span edit)
        t_mit = time.perf_counter()
        mitigated, edits, non_factual_spans = self.mitigator.mitigate(draft, results)
        latencies["stage4_mitigate_ms"] = (time.perf_counter() - t_mit) * 1000.0

        # Step 5: Single re-verification pass on y_hat_t (ignoring non-factual hedge brackets)
        t_rev = time.perf_counter()
        reverified_results: list[VerificationResult] = []
        if self.run_reverification and mitigated:
            cleaned_for_recheck = self.mitigator.strip_non_factual_hedges(mitigated)
            if cleaned_for_recheck:
                _, reverified_results, _ = self.verify_draft(cleaned_for_recheck, pages)
        latencies["stage4_reverify_ms"] = (time.perf_counter() - t_rev) * 1000.0

        # Step 6: Update verified-only dialogue history H_t (Eq. 9) and claim ledger
        self.history = self.mitigator.update_history(
            self.history,
            query=query,
            draft_response=draft,
            mitigated_response=mitigated,
        )
        self.ledger = self.mitigator.update_ledger(self.ledger, self._turn_idx, results)

        latencies["total_verification_ms"] = (
            latencies.get("stage1_decompose_ms", 0.0)
            + latencies.get("stage2_verify_ms", 0.0)
            + latencies.get("stage3_aggregate_ms", 0.0)
            + latencies.get("stage4_mitigate_ms", 0.0)
            + latencies.get("stage4_reverify_ms", 0.0)
        )

        return TurnResult(
            turn_idx=self._turn_idx,
            query=query,
            retrieval_query=retrieval_query,
            retrieved_pages=[p.page_idx for p in pages],
            draft_response=draft,
            mitigated_response=mitigated,
            claims=claims,
            verification_results=results,
            reverified_results=reverified_results,
            edits=edits,
            non_factual_spans=non_factual_spans,
            ledger=list(self.ledger),
            stage_latencies_ms=latencies,
            unaligned_claims=list(self.decomposer.last_unaligned_claims),
        )


def summarize_verdicts(results: list[VerificationResult]) -> dict[str, int]:
    """Count Supported, Contradicted, and Unverifiable verdicts."""
    return {
        Verdict.SUPPORTED.value: sum(1 for r in results if r.verdict == Verdict.SUPPORTED),
        Verdict.CONTRADICTED.value: sum(1 for r in results if r.verdict == Verdict.CONTRADICTED),
        Verdict.UNVERIFIABLE.value: sum(1 for r in results if r.verdict == Verdict.UNVERIFIABLE),
    }
