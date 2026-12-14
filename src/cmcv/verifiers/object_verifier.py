"""Stage 2 Object Verifier (obj) with class-wise negative reliability & page-scope rule."""

from __future__ import annotations

from typing import Any

from cmcv.cache import PageCache, compute_image_hash
from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, PageEvidence, VerifierEvidence
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.cpu_backends import CPUObjectDetector, assess_page_quality


class GroundingDINODetector:
    """Optional GPU Grounding DINO detector (requires `cmcv[gpu]`)."""

    version = "grounding-dino-base-v1"

    def __init__(self, model_name: str = "IDEA-Research/grounding-dino-base", device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:  # pragma: no cover - optional GPU path
            raise ImportError(
                "GroundingDINODetector requires `cmcv[gpu]`. Install with `pip install -e '.[gpu]'`."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name).to(
            self.device
        )
        self._model.eval()

    def detect(self, page: PageEvidence, entity_query: str, box_threshold: float = 0.30) -> list[BoundingBox]:
        self._ensure_loaded()
        import torch

        image = page.load_image()
        w, h = image.size
        text = entity_query.strip().lower()
        if not text.endswith("."):
            text += "."
        inputs = self._processor(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=box_threshold,
            target_sizes=[(h, w)],
        )[0]
        boxes: list[BoundingBox] = []
        for score, box, label in zip(
            results["scores"], results["boxes"], results["labels"], strict=True
        ):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            boxes.append(
                BoundingBox(
                    x1=max(0.0, min(1.0, x1 / w)),
                    y1=max(0.0, min(1.0, y1 / h)),
                    x2=max(0.0, min(1.0, x2 / w)),
                    y2=max(0.0, min(1.0, y2 / h)),
                    label=str(label),
                    confidence=float(score),
                    page_idx=page.page_idx,
                )
            )
        return boxes


class ObjectVerifier(BaseVerifier):
    """Verifies object existence claims (tau = obj) returning (sigma+, sigma-)."""

    version = "obj-verifier-v1"

    def __init__(
        self,
        detector: Any | None = None,
        cache: PageCache | None = None,
        box_threshold: float = 0.30,
        default_neg_reliability: float = 0.85,
        class_neg_reliability: dict[str, float] | None = None,
        min_resolution_px: int = 128,
        blur_laplacian_threshold: float = 25.0,
    ) -> None:
        self.detector = detector or CPUObjectDetector()
        self.cache = cache
        self.box_threshold = box_threshold
        self.default_neg_reliability = default_neg_reliability
        self.class_neg_reliability = class_neg_reliability or {}
        self.min_resolution_px = min_resolution_px
        self.blur_laplacian_threshold = blur_laplacian_threshold

    def detect_entity(self, page: PageEvidence, entity: str) -> list[BoundingBox]:
        """Detect boxes for `entity`, consulting index-time PageCache first."""
        img = page.load_image()
        page_hash = compute_image_hash(img)
        if self.cache is not None and not page.metadata.get("gt_detections"):
            cached = self.cache.get_boxes(page_hash, entity)
            if cached is not None:
                return [b.model_copy(update={"page_idx": page.page_idx}) for b in cached]

        boxes = self.detector.detect(page, entity)
        filtered = [b for b in boxes if b.confidence >= self.box_threshold]
        if self.cache is not None and not page.metadata.get("gt_detections"):
            self.cache.put_boxes(page_hash, entity, filtered)
        return filtered

    def _effective_rho(self, entity: str, page: PageEvidence, quality: dict[str, Any]) -> float:
        base_rho = float(
            self.class_neg_reliability.get(entity.lower().strip(), self.default_neg_reliability)
        )
        # Quality degradation suppresses absence-based refutation reliability
        if quality.get("is_degraded", False) or page.quality_flags.get("degraded", False):
            return 0.0
        return max(0.0, min(1.0, base_rho))

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        entity = (claim.target_entity or claim.text).strip()
        if not entity:
            return self.unjudgeable(page.page_idx, CauseTag.UNJUDGEABLE, self.version)

        img = page.load_image()
        quality = assess_page_quality(
            img,
            min_resolution_px=self.min_resolution_px,
            blur_threshold=self.blur_laplacian_threshold,
        )
        is_degraded = bool(quality["is_degraded"] or page.quality_flags.get("degraded", False))
        boxes = self.detect_entity(page, entity)

        if boxes:
            best_box = max(boxes, key=lambda b: b.confidence)
            sigma_plus = float(max(0.0, min(1.0, best_box.confidence)))
            if is_degraded:
                sigma_plus *= float(quality["quality_factor"])
            rho = self._effective_rho(entity, page, quality)
            # Absence-based refutation permitted ONLY if page-scoped and not degraded
            if claim.page_scope is not None and not is_degraded:
                sigma_minus = float(max(0.0, min(1.0, rho * (1.0 - sigma_plus))))
            else:
                sigma_minus = 0.0
            return VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=sigma_plus,
                sigma_minus=sigma_minus,
                raw_sigma_plus=sigma_plus,
                raw_sigma_minus=sigma_minus,
                bbox=best_box,
                cause_tag=CauseTag.NONE if sigma_plus >= 0.5 else CauseTag.LOW_RELIABILITY,
                verifier_version=self.version,
                details={"num_boxes": len(boxes), "quality": quality},
            )

        # No boxes found
        if is_degraded:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.QUALITY_DEGRADED,
                self.version,
                details={"quality": quality},
            )
        if claim.page_scope is None:
            # Unscoped claims cannot be refuted from single-page absence
            return self.unjudgeable(
                page.page_idx,
                CauseTag.UNSCOPED_ABSENCE,
                self.version,
                details={"quality": quality},
            )

        rho = self._effective_rho(entity, page, quality)
        sigma_minus = float(max(0.0, min(1.0, rho)))
        return VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=0.0,
            sigma_minus=sigma_minus,
            raw_sigma_plus=0.0,
            raw_sigma_minus=sigma_minus,
            cause_tag=CauseTag.NOT_FOUND,
            verifier_version=self.version,
            details={"num_boxes": 0, "rho": rho, "quality": quality},
        )
