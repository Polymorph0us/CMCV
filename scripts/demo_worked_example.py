"""Reproduces the Table 4 worked example end-to-end through all 4 stages of CMCV."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.run_local_benchmark import render_bar_chart_scene, render_document_table

from cmcv.pipeline import CMCVPipeline
from cmcv.schemas import PageEvidence


def run_worked_example() -> dict[str, object]:
    """Run the Table 4 worked example on real rendered PNG pages."""
    page1 = PageEvidence(
        page_id="doc_page_1",
        page_idx=1,
        image=render_document_table([("2021", "2.1"), ("2022", "3.4")], title="Overview"),
        text_hint="overview 2021 2022",
    )
    # Page 2 visually contains: 4 blue bars, legend on the right, 2023 value = 4.5, NO dashed trend line
    page2 = PageEvidence(
        page_id="chart_page_2",
        page_idx=2,
        image=render_bar_chart_scene(
            num_bars=4,
            bar_color="blue",
            legend_side="right",
            ocr_pairs=[("2023", "4.5")],
            has_dashed_line=False,
        ),
        text_hint="chart blue bars legend 2023 4.5",
    )

    draft = (
        "There are three blue bars on page 2, the legend is at the left of the plot on page 2, "
        "and the 2023 value is 4.5 on page 2. A dashed trend line is shown."
    )

    pipeline = CMCVPipeline()
    turn = pipeline.run_turn(
        query="Summarize the chart on page 2.",
        evidence_pages=[page1, page2],
        draft_response=draft,
    )

    print("=== CMCV Table 4 Worked Example (End-to-End Algorithm 1) ===")
    print(f"Draft y_t:     {turn.draft_response}")
    print(f"Mitigated y^t: {turn.mitigated_response}\n")
    print("Stage 1-3 Claim Verdicts & Provenance:")
    for vr in turn.verification_results:
        c = vr.claim
        print(
            f"  [{c.claim_type.value:4s}] span={c.span} quote={c.quote!r}\n"
            f"         Verdict={vr.verdict.value:12s} S+={vr.s_plus:.3f} S-={vr.s_minus:.3f} "
            f"(theta+={vr.theta_plus:.3f}, theta-={vr.theta_minus:.3f}) "
            f"tag={vr.cause_tag.value} page={vr.provenance.best_page_idx}"
        )
    print("\nStage 4 Right-to-Left Edits:")
    for ed in turn.edits:
        print(f"  - [{ed.action:7s}] {ed.original_text!r} -> {ed.new_text!r} (non_factual={ed.is_non_factual})")
    print(f"\nVerified Ledger Entries: {len(turn.ledger)}")
    print(f"Non-Factual Hedge Spans: {turn.non_factual_spans}")
    return {
        "draft": turn.draft_response,
        "mitigated": turn.mitigated_response,
        "verdicts": [(vr.claim.claim_type.value, vr.claim.quote, vr.verdict.value) for vr in turn.verification_results],
    }


if __name__ == "__main__":
    run_worked_example()
