"""Mentor wrapper that supports optional experience candidates."""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..llm import call_llm
from ..skill_lib.render import list_card_ids
from .prompt_e import advisory_soft_ok, build_mentor_user


@dataclass
class MentorOutputE:
    advisory_reading: str
    picked_U_ids: List[str]
    picked_T_ids: List[str]
    picked_E_ids: List[str] = field(default_factory=list)
    raw: str = ""
    warnings: List[str] = field(default_factory=list)


_JSON_BLOB_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> Optional[Dict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOB_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class MentorE:
    """Mentor variant that accepts optional experience candidates."""

    def __init__(
        self,
        skill_md: str,
        model_name: Optional[str] = None,
        sampling: Optional[Dict] = None,
    ) -> None:
        self.skill_md = skill_md
        self.model_name = model_name
        self.sampling = sampling or {"temperature": 0.2, "top_p": 0.9, "max_tokens": 2048}
        self._valid_U = set(list_card_ids(skill_md, "U"))
        self._valid_T = set(list_card_ids(skill_md, "T"))

    def run(
        self,
        question: str,
        image_paths: List[str],
        experience_candidates: Optional[List[Tuple[str, str]]] = None,
        experience_image_paths: Optional[List[str]] = None,
    ) -> MentorOutputE:
        candidates = experience_candidates or []
        valid_E = {eid for eid, _ in candidates}

        test_images = list(image_paths or [])
        e_images = list(experience_image_paths or [])
        vlm_images = test_images + e_images

        user_text = build_mentor_user(
            self.skill_md,
            question,
            experience_candidates=candidates,
            n_test_images=len(test_images),
            n_attached_e_images=len(e_images),
        )
        raw = call_llm(
            system="",
            user_text=user_text,
            image_paths=vlm_images,
            model_name=self.model_name,
            sampling=self.sampling,
        )
        warnings: List[str] = []
        parsed = _extract_json(raw)
        if parsed is None:
            warnings.append("mentor JSON parse failed; falling back to empty picks")
            return MentorOutputE(
                advisory_reading="",
                picked_U_ids=[],
                picked_T_ids=[],
                picked_E_ids=[],
                raw=raw,
                warnings=warnings,
            )

        advisory = str(parsed.get("advisory_reading", "")).strip()
        picked_u = [x for x in parsed.get("picked_U_ids", []) if isinstance(x, str)]
        picked_t = [x for x in parsed.get("picked_T_ids", []) if isinstance(x, str)]
        picked_e = [x for x in parsed.get("picked_E_ids", []) if isinstance(x, str)]

        picked_u_kept = [i for i in picked_u if i in self._valid_U]
        picked_t_kept = [i for i in picked_t if i in self._valid_T]
        picked_e_kept = [i for i in picked_e if i in valid_E][:2]

        if len(picked_u_kept) != len(picked_u):
            warnings.append(f"dropped {len(picked_u) - len(picked_u_kept)} unknown U ids")
        if len(picked_t_kept) != len(picked_t):
            warnings.append(f"dropped {len(picked_t) - len(picked_t_kept)} unknown T ids")
        if len(picked_e) > 2:
            warnings.append(f"picked_E_ids >2; kept first 2")
        if len([i for i in picked_e if i not in valid_E]) > 0:
            warnings.append("dropped unknown E ids")

        if advisory and not advisory_soft_ok(advisory):
            warnings.append("advisory_reading contains hard-imperative tokens")

        return MentorOutputE(
            advisory_reading=advisory,
            picked_U_ids=picked_u_kept,
            picked_T_ids=picked_t_kept,
            picked_E_ids=picked_e_kept,
            raw=raw,
            warnings=warnings,
        )