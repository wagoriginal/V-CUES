"""Embedding-based retrieval for benchmark-local experience entries."""

import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import requests


DEFAULT_ENDPOINT = "https://api.openai.com/v1"
DEFAULT_MODEL = "text-embedding-3-small"
API_TIMEOUT = 60
MAX_RETRIES = 3
BATCH_SIZE = 30


EntryVal = Union[str, Dict[str, str]]


def _normalize_entry(v: EntryVal) -> Dict[str, str]:
    if isinstance(v, dict):
        return {
            "text": str(v.get("text", "")),
            "visual_case_cue": str(v.get("visual_case_cue", "")),
            "lesson": str(v.get("lesson", "")),
        }
    s = str(v)
    return {"text": s, "visual_case_cue": "", "lesson": s}


class ExperienceRetriever:
    def __init__(
        self,
        entries: Dict[str, EntryVal],
        cache_dir: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
        embedding_endpoint: Optional[str] = None,
    ):
        self.entries: Dict[str, Dict[str, str]] = {
            k: _normalize_entry(v) for k, v in entries.items()
        }
        self.embedding_model = (
            embedding_model
            or os.environ.get("EXPERIENCE_EMBEDDING_MODEL")
            or DEFAULT_MODEL
        )
        self.api_key = (
            embedding_api_key
            or os.environ.get("EXPERIENCE_EMBEDDING_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Set EXPERIENCE_EMBEDDING_API_KEY (or OPENAI_API_KEY) "
                "for the E retriever."
            )
        endpoint = (
            embedding_endpoint
            or os.environ.get("EXPERIENCE_EMBEDDING_ENDPOINT")
            or DEFAULT_ENDPOINT
        )
        if "/v1" not in endpoint:
            endpoint = endpoint.rstrip("/") + "/v1"
        else:
            endpoint = endpoint.rstrip("/")
        self.endpoint = endpoint
        self.cache_dir = cache_dir
        # Two parallel indices: eid -> embedding
        self._emb_lesson: Dict[str, np.ndarray] = {}
        self._emb_cue: Dict[str, np.ndarray] = {}

        if self.entries:
            self._load_or_build()

    # ------------- embedding API -----------------------------------------
    def _post(self, payload: dict) -> Optional[dict]:
        url = f"{self.endpoint}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for attempt in range(MAX_RETRIES):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=API_TIMEOUT)
                r.raise_for_status()
                return r.json()
            except requests.exceptions.RequestException as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                print(f"[E retriever] embedding request failed: {e}")
                return None
        return None

    def _embed_batch(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            data = self._post({"model": self.embedding_model, "input": batch})
            if not data:
                continue
            items = data.get("data", []) or []
            # Sort by `index` if the API populates it (OpenAI-style guarantees it).
            items = sorted(items, key=lambda it: it.get("index", 0))
            for j, item in enumerate(items):
                emb = item.get("embedding")
                if emb is None or j >= len(batch):
                    continue
                arr = np.array(emb, dtype=np.float32)
                if arr.size == 0 or float(np.linalg.norm(arr)) == 0.0:
                    continue
                out[i + j] = arr
        return out

    def _embed_one(self, text: str) -> Optional[np.ndarray]:
        if not text or not text.strip():
            return None
        data = self._post({"model": self.embedding_model, "input": text})
        if not data:
            return None
        items = data.get("data", [])
        if not items:
            return None
        emb = items[0].get("embedding")
        if emb is None:
            return None
        arr = np.array(emb, dtype=np.float32)
        if arr.size == 0 or float(np.linalg.norm(arr)) == 0.0:
            return None
        return arr

    # ------------- cache --------------------------------------------------
    def _lib_hash(self) -> str:
        payload = json.dumps(
            sorted((k, v) for k, v in self.entries.items()),
            ensure_ascii=False,
            sort_keys=True,
        )
        payload += f"|model={self.embedding_model}"
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def _cache_path(self) -> Optional[str]:
        if not self.cache_dir:
            return None
        os.makedirs(self.cache_dir, exist_ok=True)
        return os.path.join(
            self.cache_dir, f"embeddings_dual_{self._lib_hash()[:12]}.npz"
        )

    def _load_or_build(self) -> None:
        path = self._cache_path()
        if path and os.path.exists(path):
            try:
                blob = np.load(path, allow_pickle=True)
                ids = list(blob["ids"])
                l_mat = blob["l_mat"]
                c_mat = blob["c_mat"]
                l_has = blob["l_has"]
                c_has = blob["c_has"]
                if set(ids) == set(self.entries.keys()):
                    self._emb_lesson = {
                        eid: l_mat[i]
                        for i, eid in enumerate(ids)
                        if bool(l_has[i])
                    }
                    self._emb_cue = {
                        eid: c_mat[i]
                        for i, eid in enumerate(ids)
                        if bool(c_has[i])
                    }
                    return
            except Exception as e:
                print(f"[E retriever] cache load failed: {e}")

        ids = list(self.entries.keys())
        lesson_texts = [self.entries[i]["lesson"] or self.entries[i]["text"] for i in ids]
        cue_texts = [self.entries[i]["visual_case_cue"] for i in ids]

        lesson_vecs = self._embed_batch(lesson_texts)
        # Only embed non-empty cue rows; keep alignment with ids order.
        cue_input_idx = [k for k, t in enumerate(cue_texts) if t and t.strip()]
        cue_input_texts = [cue_texts[k] for k in cue_input_idx]
        cue_vecs_dense = self._embed_batch(cue_input_texts) if cue_input_texts else []
        cue_vecs: List[Optional[np.ndarray]] = [None] * len(ids)
        for k, v in zip(cue_input_idx, cue_vecs_dense):
            cue_vecs[k] = v

        self._emb_lesson = {ids[i]: v for i, v in enumerate(lesson_vecs) if v is not None}
        self._emb_cue = {ids[i]: v for i, v in enumerate(cue_vecs) if v is not None}

        if path and (self._emb_lesson or self._emb_cue):
            dim = None
            for v in list(self._emb_lesson.values()) + list(self._emb_cue.values()):
                dim = v.shape[0]
                break
            if dim is None:
                return
            l_mat = np.zeros((len(ids), dim), dtype=np.float32)
            c_mat = np.zeros((len(ids), dim), dtype=np.float32)
            l_has = np.zeros(len(ids), dtype=np.bool_)
            c_has = np.zeros(len(ids), dtype=np.bool_)
            for i, eid in enumerate(ids):
                if eid in self._emb_lesson:
                    l_mat[i] = self._emb_lesson[eid]
                    l_has[i] = True
                if eid in self._emb_cue:
                    c_mat[i] = self._emb_cue[eid]
                    c_has[i] = True
            np.savez(
                path,
                ids=np.array(ids),
                l_mat=l_mat, c_mat=c_mat,
                l_has=l_has, c_has=c_has,
            )

    # ------------- retrieval --------------------------------------------
    @staticmethod
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _top_from_index(
        self,
        q: np.ndarray,
        index: Dict[str, np.ndarray],
        k: int,
        exclude: set,
    ) -> List[Tuple[str, float]]:
        if not index:
            return []
        scored = [
            (eid, self._cos(q, vec))
            for eid, vec in index.items()
            if eid not in exclude
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        exclude_ids: Optional[Iterable[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Union top-K over the two indices. Score = max across indices."""
        if not (self._emb_lesson or self._emb_cue):
            return []
        q = self._embed_one(query)
        if q is None:
            return []
        exclude = set(exclude_ids or ())
        by_id: Dict[str, float] = {}
        for eid, s in self._top_from_index(q, self._emb_lesson, top_k, exclude):
            by_id[eid] = max(by_id.get(eid, -1.0), s)
        for eid, s in self._top_from_index(q, self._emb_cue, top_k, exclude):
            by_id[eid] = max(by_id.get(eid, -1.0), s)
        merged = sorted(by_id.items(), key=lambda x: x[1], reverse=True)
        return merged[:top_k]
