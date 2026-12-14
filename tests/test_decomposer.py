"""Tests for Stage 1 atomic claim decomposition, span alignment, overlap merging, and scope parsing."""

from cmcv.decomposer import (
    OpenAICompatibleDecomposer,
    RuleBasedDecomposer,
    align_quote_to_response,
    merge_overlapping_spans,
    parse_page_scope,
)
from cmcv.schemas import AtomicClaim, ClaimType


def test_parse_page_scope_patterns() -> None:
    assert parse_page_scope("There are three bars on page 2.") == [2]
    assert parse_page_scope("See pages 1 and 3 for details.") == [1, 3]
    assert parse_page_scope("As shown in Figure 4, revenue grew.") == [4]
    assert parse_page_scope("There is a blue bar.") is None


def test_exact_and_fuzzy_quote_alignment() -> None:
    resp = "On page 2, the 2023 value is 4.5 and the legend is at the left of the plot."
    assert align_quote_to_response(resp, "the 2023 value is 4.5") == (11, 32)

    # Slight punctuation/wording variation >= 0.85 threshold
    fuzzy = align_quote_to_response(resp, "legend is at the left of plot", fuzzy_threshold=0.80)
    assert fuzzy is not None
    assert "legend" in resp[fuzzy[0] : fuzzy[1]]

    # Completely mismatched quote must fail alignment
    assert align_quote_to_response(resp, "completely unrelated zebra sentence", fuzzy_threshold=0.85) is None


def test_open_ai_decomposer_logs_unaligned_claims() -> None:
    dec = OpenAICompatibleDecomposer(fuzzy_threshold=0.85)
    resp = "There are three blue bars on page 2."
    items = [
        {"quote": "three blue bars", "claim_type": "cnt", "expected_count": 3, "target_entity": "blue bars"},
        {"quote": "nonexistent phantom quote here", "claim_type": "obj", "target_entity": "ghost"},
    ]
    claims = dec.align_structured_claims(resp, items)
    assert len(claims) == 1
    assert dec.last_unaligned_claims == ["nonexistent phantom quote here"]


def test_merge_overlapping_spans_deterministic() -> None:
    c1 = AtomicClaim(
        claim_id="c1",
        text="bars present",
        quote="three blue bars",
        claim_type=ClaimType.OBJ,
        span=(10, 25),
    )
    c2 = AtomicClaim(
        claim_id="c2",
        text="3 bars",
        quote="three",
        claim_type=ClaimType.CNT,
        span=(10, 15),
    )
    c3 = AtomicClaim(
        claim_id="c3",
        text="2023: 4.5",
        quote="the 2023 value is 4.5",
        claim_type=ClaimType.OCR,
        span=(30, 51),
    )
    merged = merge_overlapping_spans([c1, c2, c3])
    assert len(merged) == 2
    assert merged[0].claim_type == ClaimType.CNT
    assert merged[1].claim_type == ClaimType.OCR


def test_rule_based_decomposer_preserves_decimals_and_excludes_connectives() -> None:
    dec = RuleBasedDecomposer()
    resp = (
        "Therefore, in summary this suggests strong growth. "
        "There are three blue bars on page 2, the legend is at the left of the plot, "
        "the 2023 value is 4.5, and a dashed trend line is shown."
    )
    claims = dec.decompose(resp)
    types = [c.claim_type for c in claims]
    assert ClaimType.CNT in types
    assert ClaimType.ATTR in types
    assert ClaimType.SPA in types
    assert ClaimType.OCR in types
    assert ClaimType.OBJ in types
    ocr_claims = [c for c in claims if c.claim_type == ClaimType.OCR]
    assert ocr_claims[0].ocr_anchor == "2023"
    assert ocr_claims[0].ocr_value == "4.5"
    assert all("therefore" not in c.quote.lower() for c in claims)
    # Verify disjoint sorted spans
    for i in range(len(claims) - 1):
        assert claims[i].span[1] <= claims[i + 1].span[0]
