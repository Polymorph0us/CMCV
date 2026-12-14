"""Runner for all 6 Table 6 ablations plus Full CMCV."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from benchmarks.metrics import paired_mcnemar_test, summarize_claim_metrics
from cmcv.pipeline import CMCVPipeline
from cmcv.schemas import PageEvidence, Verdict

TABLE6_ABLATIONS: list[str] = [
    "full_cmcv",
    "no_typed_routing",
    "no_geometry_layer",
    "binary_verdict",
    "fixed_theta_plus",
    "no_page_binding",
    "full_history",
]


def evaluate_ablation_on_cases(
    ablation_name: str,
    cases: list[dict[str, Any]],
    pipeline_factory: Callable[[str], CMCVPipeline] | None = None,
) -> tuple[dict[str, Any], list[Verdict]]:
    """Run a single ablation preset across standardized claim-verification cases."""
    factory = pipeline_factory or (lambda name: CMCVPipeline.from_config_file(ablation_name=name))
    pipe = factory(ablation_name)

    preds: list[Verdict] = []
    golds: list[Verdict] = []
    confs: list[float] = []
    pred_spans: list[tuple[int, int]] = []
    gold_spans: list[tuple[int, int]] = []

    for case in cases:
        pages: list[PageEvidence] = case["pages"]
        draft: str = case["draft"]
        query: str = case.get("query", "Describe the image.")
        turn = pipe.run_turn(query=query, evidence_pages=pages, draft_response=draft)

        # Match each gold claim expectation deterministically by index or substring overlap
        for exp in case["expected_claims"]:
            gold_span: tuple[int, int] = tuple(exp["span"])
            gold_verdict: Verdict = exp["verdict"]
            matched_vr = None
            best_overlap = -1
            for vr in turn.verification_results:
                ps, pe = vr.claim.span
                gs, ge = gold_span
                ov = max(0, min(pe, ge) - max(ps, gs))
                if ov > best_overlap:
                    best_overlap = ov
                    matched_vr = vr

            if matched_vr is not None and best_overlap > 0:
                preds.append(matched_vr.verdict)
                confs.append(max(matched_vr.s_plus, matched_vr.s_minus))
                pred_spans.append(matched_vr.claim.span)
            else:
                preds.append(Verdict.UNVERIFIABLE)
                confs.append(0.0)
                pred_spans.append((0, 0))
            golds.append(gold_verdict)
            gold_spans.append(gold_span)

    metrics = summarize_claim_metrics(
        preds=preds,
        golds=golds,
        confidences=confs,
        pred_spans=pred_spans,
        gold_spans=gold_spans,
    )
    metrics["ablation"] = ablation_name
    return metrics, preds


def run_all_table6_ablations(
    cases: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Run Full CMCV and all 6 Table 6 ablations, including paired McNemar tests vs Full CMCV."""
    results: dict[str, dict[str, Any]] = {}
    full_preds: list[Verdict] = []
    golds: list[Verdict] = [exp["verdict"] for c in cases for exp in c["expected_claims"]]

    for name in TABLE6_ABLATIONS:
        metrics, preds = evaluate_ablation_on_cases(name, cases)
        if name == "full_cmcv":
            full_preds = preds
        else:
            metrics["mcnemar_vs_full"] = paired_mcnemar_test(full_preds, preds, golds)
        results[name] = metrics
    return results
