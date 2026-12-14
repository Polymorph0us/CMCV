"""Stage 2 Typed Visual Verifiers for CMCV."""

from cmcv.verifiers.attribute_verifier import (
    AttributeVerifier,
    CLIPAttributeEncoder,
    mutually_exclusive_softmax,
)
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.count_verifier import (
    CountVerifier,
    deduplicate_pages,
    nms_boxes,
    poisson_binomial_pmf,
)
from cmcv.verifiers.object_verifier import GroundingDINODetector, ObjectVerifier
from cmcv.verifiers.ocr_verifier import (
    OCRVerifier,
    normalize_ocr_text,
    parse_scaled_number,
    within_numeric_tolerance,
)
from cmcv.verifiers.spatial_verifier import SpatialVerifier, compute_spatial_margin

__all__ = [
    "AttributeVerifier",
    "BaseVerifier",
    "CLIPAttributeEncoder",
    "CountVerifier",
    "GroundingDINODetector",
    "OCRVerifier",
    "ObjectVerifier",
    "SpatialVerifier",
    "compute_spatial_margin",
    "deduplicate_pages",
    "mutually_exclusive_softmax",
    "nms_boxes",
    "normalize_ocr_text",
    "parse_scaled_number",
    "poisson_binomial_pmf",
    "within_numeric_tolerance",
]
