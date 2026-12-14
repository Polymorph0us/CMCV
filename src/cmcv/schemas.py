"""Core data schemas for Cross-Modal Consistency Verification (CMCV)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class ClaimType(str, Enum):
    """Atomic claim categories handled by Stage 2 typed verifiers."""

    OBJ = "obj"
    ATTR = "attr"
    CNT = "cnt"
    SPA = "spa"
    OCR = "ocr"


class Verdict(str, Enum):
    """Three-way verification verdict (Eq. 8)."""

    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    UNVERIFIABLE = "Unverifiable"


class CauseTag(str, Enum):
    """Structured explanation tags for verification outcomes and abstentions."""

    NONE = "none"
    NOT_FOUND = "not_found"
    LOW_RELIABILITY = "low_reliability"
    CONFLICT = "conflict"
    SCOPE_MISMATCH = "scope_mismatch"
    UNJUDGEABLE = "unjudgeable"
    NON_EXCLUSIVE = "non_exclusive"
    CROWDED_OR_OUT_OF_RANGE = "crowded_or_out_of_range"
    AMBIGUOUS_GEOMETRY = "ambiguous_geometry"
    ANCHOR_MISSING = "anchor_missing"
    UNSCOPED_ABSENCE = "unscoped_absence"
    QUALITY_DEGRADED = "quality_degraded"


class BoundingBox(BaseModel):
    """Normalized [0, 1] bounding box in [x1, y1, x2, y2] order."""

    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)
    label: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    page_idx: int = 1

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def intersection_area(self, other: BoundingBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        return (ix2 - ix1) * (iy2 - iy1)

    def iou(self, other: BoundingBox) -> float:
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        if union <= 1e-12:
            return 0.0
        return inter / union

    def ioa(self, container: BoundingBox) -> float:
        """Intersection-over-Area of `self` inside `container`."""
        if self.area <= 1e-12:
            return 0.0
        return self.intersection_area(container) / self.area

    def to_pixels(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        return (
            max(0, min(img_width, int(round(self.x1 * img_width)))),
            max(0, min(img_height, int(round(self.y1 * img_height)))),
            max(0, min(img_width, int(round(self.x2 * img_width)))),
            max(0, min(img_height, int(round(self.y2 * img_height)))),
        )


class OCRToken(BaseModel):
    """Detected text token with normalized bounding box and confidence."""

    text: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox: BoundingBox
    polygon: list[tuple[float, float]] = Field(default_factory=list)
    page_idx: int = 1


class PageEvidence(BaseModel):
    """Retrieved document or scene page with image handle and optional metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_id: str
    page_idx: int = 1
    image: Image.Image | None = None
    image_path: str | None = None
    score: float = 0.0
    text_hint: str = ""
    quality_flags: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def load_image(self) -> Image.Image:
        if self.image is not None:
            return self.image
        if self.image_path is not None:
            self.image = Image.open(self.image_path).convert("RGB")
            return self.image
        raise ValueError(f"PageEvidence '{self.page_id}' has neither image nor image_path.")


class AtomicClaim(BaseModel):
    """Typed atomic claim a_i = (c_i, tau_i, s_i) extracted by Stage 1."""

    claim_id: str
    text: str
    quote: str
    claim_type: ClaimType
    span: tuple[int, int]
    page_scope: list[int] | None = None
    cited_pages: list[int] = Field(default_factory=list)
    target_entity: str = ""
    secondary_entity: str = ""
    relation: str = ""
    attribute: str = ""
    attribute_alternatives: list[str] = Field(default_factory=list)
    expected_count: int | None = None
    ocr_anchor: str = ""
    ocr_value: str = ""
    is_approximate: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerifierEvidence(BaseModel):
    """Per-page dual verification evidence (sigma_plus, sigma_minus) in [0, 1]^2."""

    page_idx: int
    sigma_plus: float = Field(default=0.0, ge=0.0, le=1.0)
    sigma_minus: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_sigma_plus: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_sigma_minus: float = Field(default=0.0, ge=0.0, le=1.0)
    bbox: BoundingBox | None = None
    secondary_bbox: BoundingBox | None = None
    cause_tag: CauseTag = CauseTag.NONE
    replacement_value: str | None = None
    replacement_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verifier_version: str = "1.0.0"
    details: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    """Full provenance record attached to every verified claim."""

    best_page_idx: int | None = None
    best_bbox: BoundingBox | None = None
    verifier_version: str = "1.0.0"
    raw_scores: dict[str, float] = Field(default_factory=dict)
    calibrated_scores: dict[str, float] = Field(default_factory=dict)
    page_attribution_mismatch: bool = False
    evidence_pages: list[int] = Field(default_factory=list)
    notes: str = ""


class VerificationResult(BaseModel):
    """Aggregated claim verification outcome produced by Stage 3."""

    claim: AtomicClaim
    verdict: Verdict
    s_plus: float = Field(..., ge=0.0, le=1.0)
    s_minus: float = Field(..., ge=0.0, le=1.0)
    theta_plus: float = Field(..., ge=0.0, le=1.0)
    theta_minus: float = Field(..., ge=0.0, le=1.0)
    cause_tag: CauseTag = CauseTag.NONE
    provenance: Provenance
    per_page_evidence: list[VerifierEvidence] = Field(default_factory=list)
    replacement_text: str | None = None
    is_non_factual: bool = False


class SpanEdit(BaseModel):
    """Single right-to-left span edit applied in Stage 4."""

    start: int
    end: int
    original_text: str
    new_text: str
    action: str
    verdict: Verdict
    is_non_factual: bool = False
    claim_id: str = ""


class LedgerEntry(BaseModel):
    """Entry in the verified-claim ledger maintained across dialogue turns."""

    turn_idx: int
    claim_id: str
    claim_text: str
    claim_type: ClaimType
    verdict: Verdict
    provenance: Provenance


class TurnResult(BaseModel):
    """Complete output of Algorithm 1 for a single Vision-RAG dialogue turn."""

    turn_idx: int
    query: str
    retrieval_query: str
    retrieved_pages: list[int]
    draft_response: str
    mitigated_response: str
    claims: list[AtomicClaim]
    verification_results: list[VerificationResult]
    reverified_results: list[VerificationResult] = Field(default_factory=list)
    edits: list[SpanEdit] = Field(default_factory=list)
    non_factual_spans: list[tuple[int, int]] = Field(default_factory=list)
    ledger: list[LedgerEntry] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    unaligned_claims: list[str] = Field(default_factory=list)
