"""Index-time SQLite/JSON cache for Grounding DINO boxes and PaddleOCR outputs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image

from cmcv.schemas import BoundingBox, OCRToken


def compute_image_hash(image: Image.Image) -> str:
    """Compute a deterministic SHA-256 digest of RGB pixel bytes and dimensions."""
    rgb = image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate page detection."""
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(resized.get_flattened_data() if hasattr(resized, "get_flattened_data") else resized.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


class PageCache:
    """Persistent SQLite cache storing per-page detections, OCR tokens, and quality metadata."""

    def __init__(self, db_path: str | Path | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        self._memory_conn: sqlite3.Connection | None = None
        if self.enabled:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            else:
                self._memory_conn = sqlite3.connect(":memory:")
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        return sqlite3.connect(self.db_path)

    def _close_if_needed(self, conn: sqlite3.Connection) -> None:
        if self._memory_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS page_artifacts (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            self._close_if_needed(conn)

    @staticmethod
    def make_key(page_hash: str, namespace: str, query_key: str = "") -> str:
        return f"{namespace}:{page_hash}:{query_key}"

    def get_json(self, cache_key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM page_artifacts WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row[0])
        finally:
            self._close_if_needed(conn)

    def put_json(self, cache_key: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO page_artifacts (cache_key, payload_json)
                VALUES (?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (cache_key, json.dumps(payload)),
            )
            conn.commit()
        finally:
            self._close_if_needed(conn)

    def get_boxes(self, page_hash: str, entity_query: str) -> list[BoundingBox] | None:
        key = self.make_key(page_hash, "boxes", entity_query.strip().lower())
        data = self.get_json(key)
        if data is None:
            return None
        return [BoundingBox(**item) for item in data.get("boxes", [])]

    def put_boxes(self, page_hash: str, entity_query: str, boxes: list[BoundingBox]) -> None:
        key = self.make_key(page_hash, "boxes", entity_query.strip().lower())
        self.put_json(key, {"boxes": [b.model_dump() for b in boxes]})

    def get_ocr(self, page_hash: str) -> list[OCRToken] | None:
        key = self.make_key(page_hash, "ocr", "all")
        data = self.get_json(key)
        if data is None:
            return None
        return [OCRToken(**item) for item in data.get("tokens", [])]

    def put_ocr(self, page_hash: str, tokens: list[OCRToken]) -> None:
        key = self.make_key(page_hash, "ocr", "all")
        self.put_json(key, {"tokens": [t.model_dump() for t in tokens]})

    def clear(self) -> None:
        if not self.enabled:
            return
        conn = self._connect()
        try:
            conn.execute("DELETE FROM page_artifacts")
            conn.commit()
        finally:
            self._close_if_needed(conn)
