"""Stage 4: Right-to-left template span editor, single re-verification, and verified-only history (Eq. 9)."""

from __future__ import annotations

import re

from cmcv.decomposer import NUMBER_WORDS
from cmcv.schemas import (
    ClaimType,
    LedgerEntry,
    SpanEdit,
    Verdict,
    VerificationResult,
)

INT_TO_WORD: dict[int, str] = {
    v: k for k, v in NUMBER_WORDS.items() if k != "no"
}

SPATIAL_PHRASE_REPLACEMENTS: dict[str, tuple[re.Pattern[str], str]] = {
    "right-of": (re.compile(r"\bleft\b", re.I), "right"),
    "left-of": (re.compile(r"\bright\b", re.I), "left"),
    "below": (re.compile(r"\b(?:above|over|on\s+top\s+of)\b", re.I), "below"),
    "above": (re.compile(r"\b(?:below|under|beneath|underneath)\b", re.I), "above"),
}


class SpanMitigator:
    """Applies deterministic right-to-left template span edits and manages verified history H_t."""

    def __init__(
        self,
        unverifiable_policy: str = "hedge",
        use_verified_only_history: bool = True,
        hedge_prefix: str = "[unverified: ",
        hedge_suffix: str = "]",
    ) -> None:
        if unverifiable_policy not in {"hedge", "remove"}:
            raise ValueError(f"Invalid unverifiable_policy: {unverifiable_policy}")
        self.unverifiable_policy = unverifiable_policy
        self.use_verified_only_history = use_verified_only_history
        self.hedge_prefix = hedge_prefix
        self.hedge_suffix = hedge_suffix

    def _template_replacement(self, res: VerificationResult) -> str | None:
        """Build deterministic template replacement for Contradicted claims; None -> excise."""
        rep = res.replacement_text
        if rep is None:
            return None
        orig = res.claim.quote
        ctype = res.claim.claim_type

        if ctype == ClaimType.CNT:
            # Preserve word vs digit style if original was a number word
            try:
                num = int(rep)
            except ValueError:
                return rep
            if orig.lower().strip() in NUMBER_WORDS and num in INT_TO_WORD:
                word = INT_TO_WORD[num]
                return word.capitalize() if orig[:1].isupper() else word
            return str(num)

        if ctype == ClaimType.ATTR:
            # Replace only the attribute adjective cleanly
            attr = res.claim.attribute
            if attr and re.search(rf"\b{re.escape(attr)}\b", orig, re.I):
                return re.sub(rf"\b{re.escape(attr)}\b", rep, orig, count=1, flags=re.I)
            return rep

        if ctype == ClaimType.SPA:
            if rep in SPATIAL_PHRASE_REPLACEMENTS:
                pat, repl = SPATIAL_PHRASE_REPLACEMENTS[rep]
                if pat.search(orig):
                    return pat.sub(repl, orig, count=1)
            return None

        if ctype == ClaimType.OCR:
            val_raw = res.claim.ocr_value.strip()
            if val_raw and val_raw in orig:
                return orig.replace(val_raw, rep, 1)
            return None

        return None

    def mitigate(
        self,
        draft_response: str,
        results: list[VerificationResult],
    ) -> tuple[str, list[SpanEdit], list[tuple[int, int]]]:
        """Apply Stage 4 edits right-to-left and return (mitigated_text, edits, non_factual_spans)."""
        if not results:
            return draft_response, [], []

        # Sort strictly right-to-left by span start so character indices never shift
        ordered = sorted(results, key=lambda r: (r.claim.span[0], r.claim.span[1]), reverse=True)
        chars = list(draft_response)
        edits_rtl: list[SpanEdit] = []

        # Track marker tokens for non-factual spans so we compute exact final offsets cleanly
        marker_pairs: list[tuple[str, str]] = []

        for res in ordered:
            s, e = res.claim.span
            if s < 0 or e > len(draft_response) or s >= e:
                continue
            orig = draft_response[s:e]

            if res.verdict == Verdict.SUPPORTED:
                edits_rtl.append(
                    SpanEdit(
                        start=s,
                        end=e,
                        original_text=orig,
                        new_text=orig,
                        action="keep",
                        verdict=res.verdict,
                        is_non_factual=False,
                        claim_id=res.claim.claim_id,
                    )
                )
                continue

            if res.verdict == Verdict.CONTRADICTED:
                templ = self._template_replacement(res)
                if templ is not None:
                    chars[s:e] = list(templ)
                    edits_rtl.append(
                        SpanEdit(
                            start=s,
                            end=e,
                            original_text=orig,
                            new_text=templ,
                            action="replace",
                            verdict=res.verdict,
                            is_non_factual=False,
                            claim_id=res.claim.claim_id,
                        )
                    )
                else:
                    # Excise contradicted span cleanly
                    chars[s:e] = []
                    edits_rtl.append(
                        SpanEdit(
                            start=s,
                            end=e,
                            original_text=orig,
                            new_text="",
                            action="excise",
                            verdict=res.verdict,
                            is_non_factual=False,
                            claim_id=res.claim.claim_id,
                        )
                    )
                continue

            # Verdict.UNVERIFIABLE
            if self.unverifiable_policy == "hedge":
                hedged = f"{self.hedge_prefix}{orig}{self.hedge_suffix}"
                chars[s:e] = list(hedged)
                marker_pairs.append((self.hedge_prefix, self.hedge_suffix))
                edits_rtl.append(
                    SpanEdit(
                        start=s,
                        end=e,
                        original_text=orig,
                        new_text=hedged,
                        action="hedge",
                        verdict=res.verdict,
                        is_non_factual=True,
                        claim_id=res.claim.claim_id,
                    )
                )
            else:
                chars[s:e] = []
                edits_rtl.append(
                    SpanEdit(
                        start=s,
                        end=e,
                        original_text=orig,
                        new_text="",
                        action="excise",
                        verdict=res.verdict,
                        is_non_factual=True,
                        claim_id=res.claim.claim_id,
                    )
                )

        edited = "".join(chars)
        # Clean minor punctuation artifacts created by span excision without touching content
        edited = re.sub(r"\s{2,}", " ", edited)
        edited = re.sub(r"\s+([,.;:!?])", r"\1", edited)
        edited = re.sub(r",\s*,+", ",", edited)
        edited = re.sub(r",\s*\.", ".", edited)
        edited = re.sub(r",\s+and\s*\.", ".", edited)
        edited = edited.strip()

        # Locate exact non-factual hedge spans in final edited text
        non_factual_spans: list[tuple[int, int]] = []
        if self.unverifiable_policy == "hedge" and self.hedge_prefix and self.hedge_suffix:
            pat = re.compile(
                re.escape(self.hedge_prefix) + r".*?" + re.escape(self.hedge_suffix),
                re.DOTALL,
            )
            for m in pat.finditer(edited):
                non_factual_spans.append((m.start(), m.end()))

        edits_ltr = list(reversed(edits_rtl))
        return edited, edits_ltr, non_factual_spans

    def strip_non_factual_hedges(self, text: str) -> str:
        """Remove non-factual hedge spans from assistant text before retrieval query expansion."""
        if not self.hedge_prefix or not self.hedge_suffix:
            return text
        pat = re.compile(
            re.escape(self.hedge_prefix) + r".*?" + re.escape(self.hedge_suffix),
            re.DOTALL,
        )
        cleaned = pat.sub("", text)
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    def update_history(
        self,
        history: list[tuple[str, str]],
        query: str,
        draft_response: str,
        mitigated_response: str,
    ) -> list[tuple[str, str]]:
        """Eq. 9: H_t = H_{t-1} U {(q_t, y_hat_t)} (or full_history ablation with y_t)."""
        stored_answer = (
            mitigated_response if self.use_verified_only_history else draft_response
        )
        return [*history, (query, stored_answer)]

    def build_retrieval_query(
        self,
        current_query: str,
        history: list[tuple[str, str]],
    ) -> str:
        """Build retrieval query using verified history while excluding non-factual hedges."""
        if not history:
            return current_query
        if not self.use_verified_only_history:
            prev_ctx = " ".join(ans for _, ans in history[-2:])
            return f"{prev_ctx} {current_query}".strip()
        cleaned_turns = [self.strip_non_factual_hedges(ans) for _, ans in history[-2:]]
        cleaned_turns = [t for t in cleaned_turns if t]
        if not cleaned_turns:
            return current_query
        return f"{' '.join(cleaned_turns)} {current_query}".strip()

    @staticmethod
    def update_ledger(
        ledger: list[LedgerEntry],
        turn_idx: int,
        results: list[VerificationResult],
    ) -> list[LedgerEntry]:
        """Append Supported claims with provenance into the persistent verified-claim ledger."""
        updated = list(ledger)
        for res in results:
            if res.verdict == Verdict.SUPPORTED:
                updated.append(
                    LedgerEntry(
                        turn_idx=turn_idx,
                        claim_id=res.claim.claim_id,
                        claim_text=res.claim.text,
                        claim_type=res.claim.claim_type,
                        verdict=res.verdict,
                        provenance=res.provenance,
                    )
                )
        return updated
