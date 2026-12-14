"""Tests for Stage 4 right-to-left editing, single re-verification, Eq. 9 history, and hedge exclusion."""

from benchmarks.run_local_benchmark import render_bar_chart_scene

from cmcv.mitigator import SpanMitigator
from cmcv.pipeline import CMCVPipeline
from cmcv.schemas import (
    AtomicClaim,
    ClaimType,
    PageEvidence,
    Provenance,
    Verdict,
    VerificationResult,
)


def test_right_to_left_edits_and_hedge_tracking() -> None:
    draft = "There are three blue bars, and a phantom unicorn is shown."
    c_cnt = AtomicClaim(
        claim_id="c1",
        text="3 blue bars",
        quote="three",
        claim_type=ClaimType.CNT,
        span=(10, 15),
        expected_count=3,
    )
    c_attr = AtomicClaim(
        claim_id="c2",
        text="bars is blue",
        quote="blue",
        claim_type=ClaimType.ATTR,
        span=(16, 20),
        attribute="blue",
    )
    c_obj = AtomicClaim(
        claim_id="c3",
        text="phantom unicorn is present",
        quote="a phantom unicorn is shown",
        claim_type=ClaimType.OBJ,
        span=(31, 57),
        target_entity="phantom unicorn",
    )

    vr1 = VerificationResult(
        claim=c_cnt,
        verdict=Verdict.CONTRADICTED,
        s_plus=0.1,
        s_minus=0.8,
        theta_plus=0.55,
        theta_minus=0.65,
        provenance=Provenance(best_page_idx=1),
        replacement_text="4",
    )
    vr2 = VerificationResult(
        claim=c_attr,
        verdict=Verdict.SUPPORTED,
        s_plus=0.9,
        s_minus=0.05,
        theta_plus=0.62,
        theta_minus=0.65,
        provenance=Provenance(best_page_idx=1),
    )
    vr3 = VerificationResult(
        claim=c_obj,
        verdict=Verdict.UNVERIFIABLE,
        s_plus=0.0,
        s_minus=0.0,
        theta_plus=0.65,
        theta_minus=0.65,
        provenance=Provenance(best_page_idx=1),
        is_non_factual=True,
    )

    mit = SpanMitigator(unverifiable_policy="hedge", use_verified_only_history=True)
    edited, edits, nf_spans = mit.mitigate(draft, [vr1, vr2, vr3])
    assert edited == "There are four blue bars, and [unverified: a phantom unicorn is shown]."
    assert len(edits) == 3
    assert len(nf_spans) == 1
    s, e = nf_spans[0]
    assert edited[s:e] == "[unverified: a phantom unicorn is shown]"

    # Non-factual hedges excluded from next-turn retrieval query
    history = mit.update_history([], "q1", draft, edited)
    assert history[0][1] == edited
    ret_q = mit.build_retrieval_query("What about 2024?", history)
    assert "phantom unicorn" not in ret_q
    assert "four blue bars" in ret_q


def test_single_reverification_and_ledger_persistence() -> None:
    page = PageEvidence(
        page_id="p1",
        page_idx=1,
        image=render_bar_chart_scene(num_bars=4, bar_color="blue", legend_side="right", ocr_pairs=[("2023", "4.5")]),
    )
    pipe = CMCVPipeline()
    res = pipe.run_turn(
        query="Check chart",
        evidence_pages=[page],
        draft_response="There are three blue bars on page 1, and the 2023 value is 4.5 on page 1.",
    )
    assert "four blue bars" in res.mitigated_response
    assert len(res.reverified_results) >= 2
    assert all(vr.verdict != Verdict.CONTRADICTED for vr in res.reverified_results)
    assert len(res.ledger) >= 2
