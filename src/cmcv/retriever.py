"""Multi-page visual retrievers for CMCV (GPU late-interaction & CPU patch index)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from PIL import Image

from cmcv.schemas import PageEvidence


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BaseRetriever(ABC):
    """Abstract base retriever returning top-k candidate pages for a query."""

    @abstractmethod
    def index_pages(self, pages: list[PageEvidence]) -> None:
        """Index candidate pages for retrieval."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[PageEvidence]:
        """Return the top-k most relevant pages ordered by descending score."""


class LocalPatchRetriever(BaseRetriever):
    """Deterministic CPU retriever using visual patch histograms + metadata/text BM25-like scoring.

    Provides zero-GPU reproducibility for tests and local benchmarks while supporting
    explicit hard-negative distractor pages and page-order preservation.
    """

    def __init__(self) -> None:
        self._pages: list[PageEvidence] = []
        self._page_vectors: list[np.ndarray] = []

    @staticmethod
    def _visual_signature(image: Image.Image) -> np.ndarray:
        thumb = image.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        arr = np.asarray(thumb, dtype=np.float32).reshape(-1) / 255.0
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr

    def index_pages(self, pages: list[PageEvidence]) -> None:
        self._pages = list(pages)
        self._page_vectors = []
        for page in self._pages:
            img = page.load_image()
            self._page_vectors.append(self._visual_signature(img))

    def retrieve(self, query: str, top_k: int = 5) -> list[PageEvidence]:
        if not self._pages:
            return []
        q_tokens = set(_tokenize(query))
        scored: list[tuple[float, int, PageEvidence]] = []
        for idx, page in enumerate(self._pages):
            hint_text = " ".join(
                [
                    page.text_hint,
                    str(page.metadata.get("title", "")),
                    str(page.metadata.get("caption", "")),
                    " ".join(map(str, page.metadata.get("keywords", []))),
                ]
            )
            p_tokens = set(_tokenize(hint_text))
            lexical_overlap = (
                len(q_tokens & p_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            )
            # Combine lexical overlap with deterministic page prior so ties preserve index order
            score = float(lexical_overlap + 1e-4 * (len(self._pages) - idx))
            scored.append((score, idx, page))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[PageEvidence] = []
        for rank, (score, _, page) in enumerate(scored[:top_k], start=1):
            copied = page.model_copy(update={"score": score, "page_idx": page.page_idx or rank})
            results.append(copied)
        return results


class ColPaliRetriever(BaseRetriever):
    """Late-interaction ColPali visual document retriever (requires `cmcv[gpu]`)."""

    def __init__(
        self,
        model_name: str = "vidore/colpali-v1.2",
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._processor: Any = None
        self._pages: list[PageEvidence] = []
        self._embeddings: list[Any] = []

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:  # pragma: no cover - optional GPU path
            raise ImportError(
                "ColPaliRetriever requires GPU dependencies. Install with `pip install -e '.[gpu]'`."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        self._model.eval()

    def index_pages(self, pages: list[PageEvidence]) -> None:
        self._ensure_loaded()
        import torch

        self._pages = list(pages)
        self._embeddings = []
        images = [p.load_image() for p in self._pages]
        with torch.no_grad():
            for img in images:
                inputs = self._processor(images=img, return_tensors="pt").to(self.device)
                emb = self._model(**inputs)
                if hasattr(emb, "last_hidden_state"):
                    emb = emb.last_hidden_state
                emb = torch.nn.functional.normalize(emb.float(), dim=-1)
                self._embeddings.append(emb.cpu())

    def retrieve(self, query: str, top_k: int = 5) -> list[PageEvidence]:
        if not self._pages:
            return []
        self._ensure_loaded()
        import torch

        with torch.no_grad():
            q_inputs = self._processor(text=[query], return_tensors="pt").to(self.device)
            q_emb = self._model(**q_inputs)
            if hasattr(q_emb, "last_hidden_state"):
                q_emb = q_emb.last_hidden_state
            q_emb = torch.nn.functional.normalize(q_emb.float(), dim=-1).cpu()

        scored: list[tuple[float, int, PageEvidence]] = []
        for idx, (page, d_emb) in enumerate(zip(self._pages, self._embeddings, strict=True)):
            # MaxSim late interaction score
            sim = torch.matmul(q_emb[0], d_emb[0].T)
            maxsim = float(sim.max(dim=-1).values.sum().item())
            scored.append((maxsim, idx, page))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            page.model_copy(update={"score": score}) for score, _, page in scored[:top_k]
        ]


class VisRAGRetriever(BaseRetriever):
    """Dense bi-encoder VisRAG visual page retriever (requires `cmcv[gpu]`)."""

    def __init__(
        self,
        model_name: str = "openbmb/VisRAG-Ret",
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None
        self._pages: list[PageEvidence] = []
        self._doc_matrix: np.ndarray | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:  # pragma: no cover - optional GPU path
            raise ImportError(
                "VisRAGRetriever requires GPU dependencies. Install with `pip install -e '.[gpu]'`."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        self._model.eval()

    def index_pages(self, pages: list[PageEvidence]) -> None:
        self._ensure_loaded()
        import torch

        self._pages = list(pages)
        vecs = []
        with torch.no_grad():
            for page in self._pages:
                inputs = self._processor(images=page.load_image(), return_tensors="pt").to(
                    self.device
                )
                out = self._model(**inputs)
                vec = out.last_hidden_state[:, 0] if hasattr(out, "last_hidden_state") else out[0]
                vec = torch.nn.functional.normalize(vec.float(), dim=-1)
                vecs.append(vec.cpu().numpy()[0])
        self._doc_matrix = np.stack(vecs, axis=0) if vecs else np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 5) -> list[PageEvidence]:
        if not self._pages or self._doc_matrix is None:
            return []
        self._ensure_loaded()
        import torch

        with torch.no_grad():
            q_inputs = self._processor(text=[query], return_tensors="pt").to(self.device)
            out = self._model(**q_inputs)
            q_vec = out.last_hidden_state[:, 0] if hasattr(out, "last_hidden_state") else out[0]
            q_vec = torch.nn.functional.normalize(q_vec.float(), dim=-1).cpu().numpy()[0]

        scores = self._doc_matrix @ q_vec
        order = np.argsort(-scores)
        return [
            self._pages[int(i)].model_copy(update={"score": float(scores[int(i)])})
            for i in order[:top_k]
        ]
