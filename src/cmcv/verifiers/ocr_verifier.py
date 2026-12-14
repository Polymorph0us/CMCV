"""Stage 2 OCR & Numeric Verifier (ocr): NFKC normalization, anchor matching, and numeric tolerance (Eq. 5)."""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from cmcv.cache import PageCache, compute_image_hash
from cmcv.schemas import (
    AtomicClaim,
    BoundingBox,
    CauseTag,
    OCRToken,
    PageEvidence,
    VerifierEvidence,
)
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.cpu_backends import load_ocr_backend

SCALE_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
    "%": 1.0,
}

NUM_UNIT_REGEX = re.compile(
    r"[$€£¥]?\s*(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|k|m|b|thousand|million|billion)?\b",
    re.I,
)


def normalize_ocr_text(text: str) -> str:
    """Apply Unicode NFKC normalization, case folding, and punctuation/whitespace cleanup."""
    nfkc = unicodedata.normalize("NFKC", text)
    folded = nfkc.casefold()
    cleaned = re.sub(r"[^\w\s.%$-]", " ", folded)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_scaled_number(text: str) -> tuple[float, str] | None:
    """Parse numeric value + unit scale (e.g. '$12.5M' -> (12500000.0, 'm'))."""
    nfkc = unicodedata.normalize("NFKC", text).strip()
    m = NUM_UNIT_REGEX.search(nfkc)
    if not m:
        return None
    raw_num = m.group("num").replace(",", "")
    try:
        val = float(raw_num)
    except ValueError:
        return None
    unit = (m.group("unit") or "").lower()
    mult = SCALE_MULTIPLIERS.get(unit, 1.0)
    return val * mult, unit


def within_numeric_tolerance(
    observed: float,
    claimed: float,
    is_approximate: bool = False,
    exact_eps_abs: float = 0.005,
    exact_eps_rel: float = 0.005,
    approx_eps_abs: float = 0.5,
    approx_eps_rel: float = 0.10,
) -> bool:
    """Evaluate Eq. 5: |x_hat - x| <= max(eps_abs, eps_rel * |x|)."""
    eps_abs = approx_eps_abs if is_approximate else exact_eps_abs
    eps_rel = approx_eps_rel if is_approximate else exact_eps_rel
    tol = max(eps_abs, eps_rel * abs(claimed))
    return abs(observed - claimed) <= tol + 1e-12


def _center_distance(b1: BoundingBox, b2: BoundingBox) -> float:
    c1 = b1.center
    c2 = b2.center
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


class OCRVerifier(BaseVerifier):
    """Verifies OCR text and numeric chart/table values (tau = ocr) per Eq. 5."""

    version = "ocr-anchor-v1"

    def __init__(
        self,
        ocr_backend: Any | None = None,
        cache: PageCache | None = None,
        anchor_match_threshold: float = 0.65,
        exact_eps_abs: float = 0.005,
        exact_eps_rel: float = 0.005,
        approx_eps_abs: float = 0.5,
        approx_eps_rel: float = 0.10,
        allow_negative_without_anchor: bool = False,
    ) -> None:
        self.ocr_backend = ocr_backend or load_ocr_backend(prefer_paddle=False)
        self.cache = cache
        self.anchor_match_threshold = anchor_match_threshold
        self.exact_eps_abs = exact_eps_abs
        self.exact_eps_rel = exact_eps_rel
        self.approx_eps_abs = approx_eps_abs
        self.approx_eps_rel = approx_eps_rel
        self.allow_negative_without_anchor = allow_negative_without_anchor

    def extract_tokens(self, page: PageEvidence) -> list[OCRToken]:
        """Run or fetch cached OCR tokens for `page`."""
        img = page.load_image()
        page_hash = compute_image_hash(img)
        if self.cache is not None:
            cached = self.cache.get_ocr(page_hash)
            if cached is not None:
                return [t.model_copy(update={"page_idx": page.page_idx}) for t in cached]

        tokens = self.ocr_backend.recognize(page)
        if self.cache is not None:
            self.cache.put_ocr(page_hash, tokens)
        return tokens

    def _find_best_anchor(self, anchor_norm: str, tokens: list[OCRToken]) -> tuple[OCRToken | None, float]:
        if not anchor_norm or not tokens:
            return None, 0.0
        anchor_digits = re.findall(r"\d+", anchor_norm)
        best_tok: OCRToken | None = None
        best_sim = 0.0
        for tok in tokens:
            t_norm = normalize_ocr_text(tok.text)
            if not t_norm:
                continue
            if t_norm == anchor_norm:
                return tok, 1.0
            # Prevent year/numeric code anchors (e.g. "2023") from fuzzy-matching "2020"
            if anchor_digits and re.findall(r"\d+", t_norm) != anchor_digits:
                continue
            sim = SequenceMatcher(None, anchor_norm, t_norm).ratio()
            # Boost substring containment when anchor has multiple words or token is clean
            if anchor_norm in t_norm or t_norm in anchor_norm:
                sim = max(sim, 0.85)
            if sim > best_sim:
                best_sim = sim
                best_tok = tok
        if best_sim >= self.anchor_match_threshold:
            return best_tok, best_sim
        return None, best_sim

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        anchor_raw = (claim.ocr_anchor or claim.target_entity or "").strip()
        claimed_val_raw = (claim.ocr_value or claim.text).strip()
        anchor_norm = normalize_ocr_text(anchor_raw)
        claimed_val_norm = normalize_ocr_text(claimed_val_raw)

        tokens = self.extract_tokens(page)
        if not tokens:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.ANCHOR_MISSING,
                self.version,
                details={"reason": "no_ocr_tokens"},
            )

        anchor_tok, anchor_sim = self._find_best_anchor(anchor_norm, tokens)
        if anchor_tok is None:
            if not self.allow_negative_without_anchor:
                return self.unjudgeable(
                    page.page_idx,
                    CauseTag.ANCHOR_MISSING,
                    self.version,
                    details={"anchor": anchor_raw, "best_sim": anchor_sim},
                )
            return self.unjudgeable(page.page_idx, CauseTag.ANCHOR_MISSING, self.version)

        # Look for value token nearest to anchor (prefer same row/column or closest spatial distance)
        claimed_num = parse_scaled_number(claimed_val_raw)
        candidate_tokens: list[tuple[float, OCRToken]] = []
        for tok in tokens:
            if tok is anchor_tok:
                continue
            dist = _center_distance(anchor_tok.bbox, tok.bbox)
            # Filter out distant unrelated tokens
            if dist > 0.35:
                continue
            if claimed_num is not None:
                parsed_tok = parse_scaled_number(tok.text)
                if parsed_tok is None:
                    continue
                # Avoid matching another year label like "2022" or "2024" when anchor is a year
                if (
                    anchor_raw.isdigit()
                    and len(anchor_raw) == 4
                    and tok.text.strip().isdigit()
                    and len(tok.text.strip()) == 4
                    and 1900 <= int(tok.text.strip()) <= 2100
                ):
                    continue
            candidate_tokens.append((dist, tok))

        if not candidate_tokens:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.ANCHOR_MISSING,
                self.version,
                details={"anchor_found": anchor_tok.text, "reason": "no_value_near_anchor"},
            )

        candidate_tokens.sort(key=lambda item: item[0])
        _, nearest_tok = candidate_tokens[0]
        raw_conf = float(min(anchor_tok.confidence, nearest_tok.confidence))
        conf = float(max(0.0, min(1.0, raw_conf * anchor_sim)))
        # Clean digital glyph matches with high anchor similarity retain token reliability
        if anchor_sim >= 0.90 and raw_conf >= 0.85:
            conf = raw_conf

        if claimed_num is not None:
            obs_num = parse_scaled_number(nearest_tok.text)
            if obs_num is None:
                return self.unjudgeable(page.page_idx, CauseTag.ANCHOR_MISSING, self.version)
            c_val, c_unit = claimed_num
            o_val, o_unit = obs_num
            # Handle percentage mismatch or scaled number comparison
            if (c_unit == "%") != (o_unit == "%"):
                ok = False
            else:
                ok = within_numeric_tolerance(
                    observed=o_val,
                    claimed=c_val,
                    is_approximate=claim.is_approximate,
                    exact_eps_abs=self.exact_eps_abs,
                    exact_eps_rel=self.exact_eps_rel,
                    approx_eps_abs=self.approx_eps_abs,
                    approx_eps_rel=self.approx_eps_rel,
                )
            sigma_plus = conf if ok else 0.0
            sigma_minus = 0.0 if ok else conf
            return VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=sigma_plus,
                sigma_minus=sigma_minus,
                raw_sigma_plus=sigma_plus,
                raw_sigma_minus=sigma_minus,
                bbox=nearest_tok.bbox,
                cause_tag=CauseTag.NONE,
                replacement_value=None if ok else nearest_tok.text,
                replacement_confidence=0.0 if ok else conf,
                verifier_version=self.version,
                details={
                    "anchor": anchor_tok.text,
                    "observed": nearest_tok.text,
                    "observed_val": o_val,
                    "claimed_val": c_val,
                    "within_tolerance": ok,
                },
            )

        # Textual OCR match
        obs_norm = normalize_ocr_text(nearest_tok.text)
        text_sim = SequenceMatcher(None, claimed_val_norm, obs_norm).ratio()
        ok = text_sim >= 0.85
        sigma_plus = conf * text_sim if ok else 0.0
        sigma_minus = 0.0 if ok else conf * (1.0 - text_sim)
        return VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=sigma_plus,
            sigma_minus=sigma_minus,
            raw_sigma_plus=sigma_plus,
            raw_sigma_minus=sigma_minus,
            bbox=nearest_tok.bbox,
            cause_tag=CauseTag.NONE,
            replacement_value=None if ok else nearest_tok.text,
            replacement_confidence=0.0 if ok else sigma_minus,
            verifier_version=self.version,
            details={"anchor": anchor_tok.text, "observed": nearest_tok.text, "text_sim": text_sim},
        )
