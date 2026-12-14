"""Vision-Language Model generators for CMCV (GPU/API and deterministic ReplayGenerator)."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from cmcv.schemas import PageEvidence


class BaseGenerator(ABC):
    """Abstract multimodal generator G(q_t, E_t, H_{t-1}) -> draft response y_t."""

    @abstractmethod
    def generate(
        self,
        query: str,
        evidence_pages: list[PageEvidence],
        history: list[tuple[str, str]] | None = None,
    ) -> str:
        """Generate a draft response grounded in retrieved evidence and prior turns."""


class ReplayGenerator(BaseGenerator):
    """Deterministic scriptable generator for unit tests, worked examples, and R4 drift benchmarks.

    Supports either a fixed response list/map or a callable `fn(query, evidence_pages, history)`
    so multi-turn R4 benchmarks can dynamically simulate history-conditioned hallucination drift.
    """

    def __init__(
        self,
        responses: dict[str, str] | list[str] | None = None,
        response_fn: Callable[[str, list[PageEvidence], list[tuple[str, str]]], str] | None = None,
        default_response: str = "",
    ) -> None:
        self.responses = responses
        self.response_fn = response_fn
        self.default_response = default_response
        self._turn_cursor = 0

    def generate(
        self,
        query: str,
        evidence_pages: list[PageEvidence],
        history: list[tuple[str, str]] | None = None,
    ) -> str:
        hist = history or []
        if self.response_fn is not None:
            return self.response_fn(query, evidence_pages, hist)
        if isinstance(self.responses, dict):
            if query in self.responses:
                return self.responses[query]
        elif isinstance(self.responses, list):
            if self._turn_cursor < len(self.responses):
                resp = self.responses[self._turn_cursor]
                self._turn_cursor += 1
                return resp
        return self.default_response


class OpenAICompatibleVLM(BaseGenerator):
    """OpenAI-compatible multimodal chat completions client (vLLM, OpenAI, LMStudio)."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens

    @staticmethod
    def _encode_page(page: PageEvidence) -> str:
        buf = io.BytesIO()
        page.load_image().save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def generate(
        self,
        query: str,
        evidence_pages: list[PageEvidence],
        history: list[tuple[str, str]] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "Answer the user question accurately using only the provided visual pages. "
                    "Cite page numbers explicitly when referencing a specific page."
                ),
            }
        ]
        for prev_q, prev_a in history or []:
            messages.append({"role": "user", "content": prev_q})
            messages.append({"role": "assistant", "content": prev_a})

        content: list[dict[str, Any]] = []
        for page in evidence_pages:
            b64 = self._encode_page(page)
            content.append({"type": "text", "text": f"[Page {page.page_idx}]"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": query})
        messages.append({"role": "user", "content": content})

        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # pragma: no cover - network API
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class Qwen25VLGenerator(BaseGenerator):
    """Local HuggingFace Qwen2.5-VL generator (requires `cmcv[gpu]`)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        max_new_tokens: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - optional GPU path
            raise ImportError(
                "Qwen25VLGenerator requires `cmcv[gpu]`. Install with `pip install -e '.[gpu]'`."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
            device_map="auto" if "cuda" in self.device else None,
        )
        self._model.eval()

    def generate(
        self,
        query: str,
        evidence_pages: list[PageEvidence],
        history: list[tuple[str, str]] | None = None,
    ) -> str:
        self._ensure_loaded()
        messages: list[dict[str, Any]] = []
        for prev_q, prev_a in history or []:
            messages.append({"role": "user", "content": [{"type": "text", "text": prev_q}]})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": prev_a}]})

        user_content: list[dict[str, Any]] = []
        images = []
        for page in evidence_pages:
            img = page.load_image()
            images.append(img)
            user_content.append({"type": "text", "text": f"Page {page.page_idx}:"})
            user_content.append({"type": "image", "image": img})
        user_content.append({"type": "text", "text": query})
        messages.append({"role": "user", "content": user_content})

        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text_prompt],
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        output_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = output_ids[:, inputs.input_ids.shape[1] :]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
