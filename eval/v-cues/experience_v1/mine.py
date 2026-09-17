"""Mining utilities for benchmark-local experience entries."""

import json
import os
import re
from typing import Any, Dict, List, Optional

from ..llm import call_llm
from .prompts import (
    INTRA_CRITIQUE_PROMPT,
    REFINE_PROMPT,
    ROLLOUT_SUMMARY_PROMPT,
)
from .traj_fmt import load_case_metadata


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_obj(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def summarize_rollout(
    question: str,
    ground_truth: str,
    trajectory: str,
    final_answer: str,
    verdict: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    user = ROLLOUT_SUMMARY_PROMPT.format(
        QUESTION=question,
        GROUND_TRUTH=ground_truth or "(not provided)",
        TRAJECTORY=trajectory,
        FINAL_ANSWER=final_answer or "(no answer)",
        VERDICT=verdict,
    )
    raw = call_llm(
        system="You produce structured cue-utilization observations. Output JSON only.",
        user_text=user,
        image_paths=None,
        model_name=model_name,
        sampling={"temperature": 0.2, "top_p": 0.9, "max_tokens": 4000},
    )
    parsed = _parse_json_obj(raw) or {}
    parsed["_raw"] = raw
    return parsed


def critique_case(
    question: str,
    ground_truth: str,
    rollout_summaries: List[Dict[str, Any]],
    image_paths: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    joined = "\n\n".join(
        f"### {rs.get('_rollout_name', f'rollout_{i}')}  "
        f"(verdict={rs.get('_verdict', 'unknown')})\n"
        + json.dumps({k: v for k, v in rs.items() if not k.startswith("_")},
                     ensure_ascii=False, indent=2)
        for i, rs in enumerate(rollout_summaries)
    )
    user = INTRA_CRITIQUE_PROMPT.format(
        QUESTION=question,
        GROUND_TRUTH=ground_truth or "(not provided)",
        ROLLOUT_SUMMARIES=joined,
    )
    raw = call_llm(
        system="You extract reusable visual-cue utilization lessons. Output JSON only.",
        user_text=user,
        image_paths=image_paths,
        model_name=model_name,
        sampling={"temperature": 0.3, "top_p": 0.9, "max_tokens": 6000},
    )
    parsed = _parse_json_obj(raw) or {"lessons": []}
    parsed["_raw"] = raw
    return parsed


def mine_one_sample(
    sample_dir: str,
    image_paths: List[str],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    meta = load_case_metadata(sample_dir)
    rollout_summaries: List[Dict[str, Any]] = []
    for r in meta["rollouts"]:
        rs = summarize_rollout(
            question=meta["question"],
            ground_truth=meta["ground_truth"],
            trajectory=r["formatted"],
            final_answer=r["final_answer"],
            verdict=r["verdict"],
            model_name=model_name,
        )
        rs["_rollout_name"] = r["name"]
        rs["_verdict"] = r["verdict"]
        rollout_summaries.append(rs)
    critique = critique_case(
        question=meta["question"],
        ground_truth=meta["ground_truth"],
        rollout_summaries=rollout_summaries,
        image_paths=image_paths,
        model_name=model_name,
    )
    return {
        "doc_id": meta["doc_id"],
        "question": meta["question"],
        "ground_truth": meta["ground_truth"],
        "n_rollouts": len(meta["rollouts"]),
        "rollout_summaries": rollout_summaries,
        "critique": critique,
    }


def refine_candidates(
    candidates: List[Dict[str, Any]],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """candidates: [{cid, visual_case_cue, lesson, supports, analysis_tags, doc_id}, ...]

    Returns {"kept": [{visual_case_cue, lesson, supports, analysis_tags,
    derived_from}, ...], "dropped": [...]}.
    """
    if not candidates:
        return {"kept": [], "dropped": []}
    listing = "\n".join(
        f"- id={c['cid']}  doc={c['doc_id']}  supports={c.get('supports', [])}  "
        f"tags={c.get('analysis_tags', [])}\n"
        f"  visual_case_cue: {c.get('visual_case_cue', '')}\n"
        f"  lesson: {c.get('lesson', '')}"
        for c in candidates
    )
    user = REFINE_PROMPT.format(CANDIDATES=listing)
    raw = call_llm(
        system="You curate a compact non-redundant lesson library. Output JSON only.",
        user_text=user,
        image_paths=None,
        model_name=model_name,
        sampling={"temperature": 0.2, "top_p": 0.9, "max_tokens": 3000},
    )
    parsed = _parse_json_obj(raw) or {"kept": [], "dropped": []}
    parsed["_raw"] = raw
    return parsed
