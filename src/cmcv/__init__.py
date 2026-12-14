"""Cross-Modal Consistency Verification (CMCV) for Vision Retrieval-Augmented Generation."""

from cmcv.aggregator import (
    EvidenceAggregator,
    analytical_union_fp_rate,
    scope_adjusted_theta_plus,
    target_per_page_fp_rate,
)
from cmcv.cache import PageCache
from cmcv.calibration import (
    IsotonicCalibrator,
    PerTypeCalibrator,
    TemperatureScaler,
    compute_ece,
    fit_wilson_lcb_threshold,
    wilson_lower_bound,
)
from cmcv.config import load_config
from cmcv.decomposer import OpenAICompatibleDecomposer, RuleBasedDecomposer
from cmcv.generator import OpenAICompatibleVLM, Qwen25VLGenerator, ReplayGenerator
from cmcv.mitigator import SpanMitigator
from cmcv.pipeline import CMCVPipeline
from cmcv.retriever import ColPaliRetriever, LocalPatchRetriever, VisRAGRetriever
from cmcv.schemas import (
    AtomicClaim,
    BoundingBox,
    CauseTag,
    ClaimType,
    LedgerEntry,
    OCRToken,
    PageEvidence,
    Provenance,
    SpanEdit,
    TurnResult,
    Verdict,
    VerificationResult,
    VerifierEvidence,
)

__version__ = "0.1.0"

__all__ = [
    "AtomicClaim",
    "BoundingBox",
    "CMCVPipeline",
    "CauseTag",
    "ClaimType",
    "ColPaliRetriever",
    "EvidenceAggregator",
    "IsotonicCalibrator",
    "LedgerEntry",
    "LocalPatchRetriever",
    "OCRToken",
    "OpenAICompatibleDecomposer",
    "OpenAICompatibleVLM",
    "PageCache",
    "PageEvidence",
    "PerTypeCalibrator",
    "Provenance",
    "Qwen25VLGenerator",
    "ReplayGenerator",
    "RuleBasedDecomposer",
    "SpanEdit",
    "SpanMitigator",
    "TemperatureScaler",
    "TurnResult",
    "Verdict",
    "VerificationResult",
    "VerifierEvidence",
    "VisRAGRetriever",
    "analytical_union_fp_rate",
    "compute_ece",
    "fit_wilson_lcb_threshold",
    "load_config",
    "scope_adjusted_theta_plus",
    "target_per_page_fp_rate",
    "wilson_lower_bound",
]
