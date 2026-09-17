"""
ours runner — thin wrapper over eval/engine/api_processors.

Per-sample flow:
    1. resolve base system prompt from eval/prompts/inference_prompts.yaml
    2. depending on arm:
         with_tools            → base only (tools enabled, no skill)
         full_skill_no_mentor  → prepend full SKILL.md
         mentor                → call Mentor.run(I, q) → compose advisory + picks
         mentor_e              → retrieve top-K E candidates + MentorE.run(...) →
                                  compose advisory + U/T picks + E texts
    3. set args._sample_system_prompt so engine.api_processors picks it up
    4. call process_single_sample(sample, args, sampling_params, rollout_idx)

Arm switching keeps everything else identical, so cross-arm A/B numbers
are directly comparable.
"""

import copy
import json
import os
import random
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import yaml


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EVAL_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

from engine.api_processors import process_single_sample  # noqa: E402

from .actor.compose import compose  # noqa: E402
from .mentor.mentor import Mentor, MentorOutput  # noqa: E402
from .mentor.mentor_e import MentorE, MentorOutputE  # noqa: E402
from .skill_lib.render import extract_cards, read_skill_md  # noqa: E402


ARM_DIRECT = "direct"
ARM_WITH_TOOLS = "with_tools"
ARM_FULL_SKILL = "full_skill_no_mentor"
ARM_MENTOR = "mentor"
ARM_MENTOR_E = "mentor_e"

# Accept the legacy arm alias.
ARM_NOSKILL = ARM_WITH_TOOLS
_ARM_ALIASES = {"noskill": ARM_WITH_TOOLS}

VALID_ARMS = (ARM_DIRECT, ARM_WITH_TOOLS, ARM_FULL_SKILL, ARM_MENTOR, ARM_MENTOR_E)

DEFAULT_PROMPTS_YAML = os.path.join(_EVAL_DIR, "prompts", "inference_prompts.yaml")
DEFAULT_TOOL_CONFIGS = os.path.join(_EVAL_DIR, "configs", "tool_configs.yaml")


def load_base_system_prompt(
    prompts_yaml_path: str = DEFAULT_PROMPTS_YAML,
    system_prompt_key: str = "multi_tool_agent_search",
) -> str:
    with open(prompts_yaml_path, "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
    return prompts["system_prompts"][system_prompt_key]


def load_tool_configs(tool_config_path: str = DEFAULT_TOOL_CONFIGS) -> Dict[str, Any]:
    if not os.path.exists(tool_config_path):
        return {}
    with open(tool_config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_args(
    output_dir: str,
    image_folder: str,
    model_name: str,
    tool_configs: Optional[Dict[str, Any]] = None,
    max_turns: int = 20,
    max_images: int = 100,
    max_total_tokens: int = 32768,
    max_pixels: int = 2000000,
    min_pixels: int = 40000,
    rollouts_per_sample: int = 2,
    image_search_max_calls: int = 5,
    web_search_max_calls: int = 7,
) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=output_dir,
        image_folder=image_folder,
        model_name=model_name,
        tool_configs=tool_configs or {},
        max_turns=max_turns,
        max_images=max_images,
        max_total_tokens=max_total_tokens,
        max_pixels=max_pixels,
        min_pixels=min_pixels,
        rollouts_per_sample=rollouts_per_sample,
        image_search_max_calls=image_search_max_calls,
        web_search_max_calls=web_search_max_calls,
    )


def _write_mentor_trace(sample_dir: str, out: MentorOutput) -> None:
    os.makedirs(sample_dir, exist_ok=True)
    with open(os.path.join(sample_dir, "mentor.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "advisory_reading": out.advisory_reading,
                "picked_U_ids": out.picked_U_ids,
                "picked_T_ids": out.picked_T_ids,
                "warnings": out.warnings,
                "raw": out.raw,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _e_entry_text(entry) -> str:
    if isinstance(entry, dict):
        return entry.get("text", "")
    return str(entry)


def _write_mentor_e_trace(
    sample_dir: str,
    out: MentorOutputE,
    e_candidates,
    attached_e_image_refs=None,
) -> None:
    os.makedirs(sample_dir, exist_ok=True)
    with open(os.path.join(sample_dir, "mentor.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "advisory_reading": out.advisory_reading,
                "picked_U_ids": out.picked_U_ids,
                "picked_T_ids": out.picked_T_ids,
                "picked_E_ids": out.picked_E_ids,
                "warnings": out.warnings,
                "raw": out.raw,
                "e_candidates": [
                    {"eid": eid, "score": float(s)} for eid, s in e_candidates
                ],
                "attached_e_image_refs": list(attached_e_image_refs or []),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def run_sample(
    sample: Dict[str, Any],
    arm: str,
    base_system_prompt: str,
    skill_md: Optional[str],
    args: SimpleNamespace,
    sampling_params: Dict[str, Any],
    mentor: Optional[Mentor],
    image_folder: str,
    seed_base: int = 42,
    mentor_e: Optional[MentorE] = None,
    e_library: Optional[Any] = None,
    e_retriever: Optional[Any] = None,
    e_top_k: int = 3,
    e_attach_images: bool = False,
    e_library_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Run one sample across `args.rollouts_per_sample` rollouts under a fixed arm.
    Returns list of per-rollout result dicts (from process_single_sample).

    The mentor_e / e_library / e_retriever / e_top_k parameters are only
    consulted when arm == ARM_MENTOR_E. Leaving them None keeps the call
    signature backward-compatible with the existing 3-arm drivers.
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"unknown arm: {arm}")

    qid = sample.get("doc_id", sample.get("question_id", "N/A"))
    sample_dir = os.path.join(args.output_dir, qid)
    os.makedirs(sample_dir, exist_ok=True)

    if arm == ARM_MENTOR:
        assert mentor is not None, "mentor arm requires a Mentor instance"
        question = sample.get("problem", sample.get("question", "")).replace("<image>\n", "").strip()
        image_paths = [os.path.join(image_folder, name) for name in sample.get("images", [])]
        mentor_out = mentor.run(question=question, image_paths=image_paths)
        _write_mentor_trace(sample_dir, mentor_out)
        picked_U_texts = extract_cards(skill_md or "", mentor_out.picked_U_ids)
        picked_T_texts = extract_cards(skill_md or "", mentor_out.picked_T_ids)
        system_prompt = compose(
            base_system_prompt=base_system_prompt,
            advisory=mentor_out.advisory_reading,
            picked_U_texts=picked_U_texts,
            picked_T_texts=picked_T_texts,
        )
    elif arm == ARM_MENTOR_E:
        assert mentor_e is not None, "mentor_e arm requires a MentorE instance"
        assert e_library is not None, "mentor_e arm requires an ExperienceLibrary"
        question = sample.get("problem", sample.get("question", "")).replace("<image>\n", "").strip()
        image_paths = [os.path.join(image_folder, name) for name in sample.get("images", [])]
        top = e_retriever.retrieve(question, top_k=e_top_k) if e_retriever else []
        candidates = [
            (eid, _e_entry_text(e_library.entries[eid]))
            for eid, _ in top if eid in e_library.entries
        ]
        experience_image_paths: List[str] = []
        attached_e_image_refs: List[str] = []
        if e_attach_images and e_library_dir and top:
            for eid, _ in top:
                refs = e_library.sidecar.get(eid, {}).get("source_image_refs", [])
                if not refs:
                    continue
                abs_p = os.path.join(e_library_dir, refs[0])
                if os.path.exists(abs_p):
                    experience_image_paths.append(abs_p)
                    attached_e_image_refs.append(refs[0])
                else:
                    print(f"[mentor_e] missing E image, skip: {abs_p}", flush=True)
        mentor_out = mentor_e.run(
            question=question,
            image_paths=image_paths,
            experience_candidates=candidates,
            experience_image_paths=experience_image_paths,
        )
        _write_mentor_e_trace(sample_dir, mentor_out, top, attached_e_image_refs)
        picked_U_texts = extract_cards(skill_md or "", mentor_out.picked_U_ids)
        picked_T_texts = extract_cards(skill_md or "", mentor_out.picked_T_ids)
        picked_E_texts = [
            _e_entry_text(e_library.entries[eid])
            for eid in mentor_out.picked_E_ids if eid in e_library.entries
        ]
        system_prompt = compose(
            base_system_prompt=base_system_prompt,
            advisory=mentor_out.advisory_reading,
            picked_U_texts=picked_U_texts,
            picked_T_texts=picked_T_texts,
            picked_E_texts=picked_E_texts,
        )
    elif arm == ARM_FULL_SKILL:
        system_prompt = compose(
            base_system_prompt=base_system_prompt,
            skill_md=skill_md,
        )
    else:
        system_prompt = base_system_prompt

    with open(os.path.join(sample_dir, "system_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(system_prompt)

    args = copy.copy(args)
    args._sample_system_prompt = system_prompt

    results = []
    for rollout_idx in range(args.rollouts_per_sample):
        seed = seed_base + rollout_idx
        random.seed(seed)
        params = dict(sampling_params)
        params["seed"] = seed
        try:
            r = process_single_sample(sample, args, params, rollout_idx=rollout_idx)
            if r:
                r["arm"] = arm
                r["rollout_idx"] = rollout_idx
                results.append(r)
        except Exception as e:
            print(f"[{qid} arm={arm} rollout={rollout_idx}] error: {e}", flush=True)
    return results