"""On-disk storage for benchmark-local experience entries."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple


def _wrap_legacy(v: Any) -> Dict[str, str]:
    if isinstance(v, dict):
        return {
            "text": str(v.get("text", "")),
            "visual_case_cue": str(v.get("visual_case_cue", "")),
            "lesson": str(v.get("lesson", "")),
        }
    return {"text": str(v), "visual_case_cue": "", "lesson": str(v)}


def _render_text(visual_case_cue: str, lesson: str) -> str:
    v = (visual_case_cue or "").strip()
    l = (lesson or "").strip()
    if v and l:
        return f"When: {v}\nLesson: {l}"
    return l or v


class ExperienceLibrary:
    def __init__(self, store_dir: str):
        self.store_dir = store_dir
        self.entries: Dict[str, Dict[str, str]] = {}
        self.sidecar: Dict[str, Dict[str, Any]] = {}

    # ------------ persistence -------------------------------------------------
    def _entries_path(self) -> str:
        return os.path.join(self.store_dir, "E.json")

    def _sidecar_path(self) -> str:
        return os.path.join(self.store_dir, "E_sidecar.json")

    def load(self) -> None:
        if os.path.exists(self._entries_path()):
            with open(self._entries_path(), "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.entries = {k: _wrap_legacy(v) for k, v in raw.items()}
        if os.path.exists(self._sidecar_path()):
            with open(self._sidecar_path(), "r", encoding="utf-8") as f:
                self.sidecar = json.load(f)

    def save(self) -> None:
        os.makedirs(self.store_dir, exist_ok=True)
        with open(self._entries_path(), "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)
        with open(self._sidecar_path(), "w", encoding="utf-8") as f:
            json.dump(self.sidecar, f, ensure_ascii=False, indent=2)

    # ------------ mutation ----------------------------------------------------
    def next_id(self) -> str:
        return f"E{len(self.entries):03d}"

    def add(
        self,
        visual_case_cue: str,
        lesson: str,
        meta: Optional[Dict[str, Any]] = None,
        text: Optional[str] = None,
    ) -> str:
        eid = self.next_id()
        rendered = text if text else _render_text(visual_case_cue, lesson)
        self.entries[eid] = {
            "text": rendered,
            "visual_case_cue": (visual_case_cue or "").strip(),
            "lesson": (lesson or "").strip(),
        }
        self.sidecar[eid] = dict(meta or {})
        self.sidecar[eid].setdefault("support_count", 1)
        self.sidecar[eid].setdefault("usage_stats", {})
        self.sidecar[eid].setdefault("analysis_tags", [])
        self.sidecar[eid].setdefault("sample_index", -1)
        return eid

    def replace(
        self,
        entries: Dict[str, Dict[str, str]],
        sidecar: Dict[str, Dict[str, Any]],
    ) -> None:
        """Replace the current library contents."""
        self.entries = {k: _wrap_legacy(v) for k, v in entries.items()}
        self.sidecar = {k: dict(v) for k, v in sidecar.items()}

    def retention_rank(self, eid: str) -> Tuple[int, int, str]:
        meta = self.sidecar.get(eid, {})
        usage = meta.get("usage_stats", {}) or {}
        hits = int(usage.get("hits", 0))
        sample_index = int(meta.get("sample_index", -1))
        return (hits, sample_index, eid)

    def keep_top(self, limit: Optional[int]) -> Dict[str, Any]:
        if limit is None or limit <= 0 or len(self.entries) <= limit:
            return {
                "before": len(self.entries),
                "after": len(self.entries),
                "limit": limit,
                "dropped": [],
                "retained": sorted(self.entries.keys()),
            }
        ranked = sorted(
            self.entries.keys(),
            key=lambda eid: self.retention_rank(eid),
            reverse=True,
        )
        retained = ranked[:limit]
        dropped = ranked[limit:]
        snapshots = []
        for eid in dropped:
            hits, sample_index, _ = self.retention_rank(eid)
            snapshots.append({
                "eid": eid,
                "hits": hits,
                "sample_index": sample_index,
            })
        self.drop(dropped)
        return {
            "before": len(ranked),
            "after": len(self.entries),
            "limit": limit,
            "dropped": snapshots,
            "retained": retained,
        }

    def drop(self, eids: List[str]) -> None:
        for eid in eids:
            self.entries.pop(eid, None)
            self.sidecar.pop(eid, None)

    # ------------ query -------------------------------------------------------
    def items(self) -> List[str]:
        return list(self.entries.keys())

    def texts(self) -> Dict[str, str]:
        """Rendered text form, {Eid: text}. Used by mentor prompt splice."""
        return {k: v["text"] for k, v in self.entries.items()}

    def lessons(self) -> Dict[str, str]:
        return {k: v["lesson"] for k, v in self.entries.items()}

    def visual_cues(self) -> Dict[str, str]:
        return {k: v["visual_case_cue"] for k, v in self.entries.items()}

    def entry(self, eid: str) -> Dict[str, str]:
        return dict(self.entries[eid])

    def __len__(self) -> int:
        return len(self.entries)
