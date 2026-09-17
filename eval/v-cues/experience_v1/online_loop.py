"""Online adaptation loop for benchmark-local experience updates."""

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EVAL_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

# Keep the tool whitelist aligned with the shared runner.
os.environ.setdefault(
    "ENABLED_TOOLS", "web_search, image_search, visit, code_interpreter"
)

from v_cues.experience_v1.image_store import stage_images  # noqa: E402
from v_cues.experience_v1.library import ExperienceLibrary  # noqa: E402
from v_cues.experience_v1.mine import mine_one_sample  # noqa: E402
from v_cues.experience_v1.retriever import ExperienceRetriever  # noqa: E402
from v_cues.experience_v1.skill_reviser import revise_and_save  # noqa: E402
from v_cues.mentor.mentor_e import MentorE  # noqa: E402
from v_cues.runner import (  # noqa: E402
    ARM_MENTOR_E,
    build_args,
    load_base_system_prompt,
    load_tool_configs,
    run_sample,
)


# Default models for mining and revision.
DEFAULT_MINE_MODEL = os.environ.get("E_MINE_MODEL", "gemini-3.1-pro-preview")
DEFAULT_REVISE_MODEL = os.environ.get("E_REVISE_MODEL", "gemini-3.1-pro-preview")


# Prevent writing benchmark-local output into protected skill directories.
PROTECTED_MEMORY_BANK_DIRS = (
    "default_skill",
    "shared_skill",
)


def _assert_safe_out_path(memory_bank_out: str) -> None:
    for guard in PROTECTED_MEMORY_BANK_DIRS:
        if guard in memory_bank_out:
            raise ValueError(
                f"refusing to write benchmark-local output into a protected "
                f"dir (matched '{guard}'): {memory_bank_out}. Use a new "
                f"memory_bank/experience_<bench>_<stamp>/SKILL.md path."
            )


def _load_samples(train_json: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    with open(train_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"train.json at {train_json} is not a list")
    if limit is not None:
        data = data[:limit]
    return data


def _resolve_image_paths(sample: Dict[str, Any], image_folder: str) -> List[str]:
    return [os.path.join(image_folder, n) for n in sample.get("images", [])]


def _sample_qid(sample: Dict[str, Any]) -> str:
    return str(sample.get("doc_id", sample.get("question_id", "N/A")))


def _read_skill(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _read_mentor_trace(sample_dir: str) -> Dict[str, Any]:
    """Read back the trace runner.run_sample wrote for the mentor_e arm."""
    p = os.path.join(sample_dir, "mentor.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def run_online_adaptation(
    bench: str,
    train_json: str,
    image_folder: str,
    s0_path: str,
    run_dir: str,
    memory_bank_out: str,
    refresh_every: int = 25,
    rollouts_per_sample: int = 2,
    top_k: int = 3,
    max_samples: Optional[int] = 100,
    seed_base: int = 42,
    model_name: Optional[str] = None,
    mine_model: str = DEFAULT_MINE_MODEL,
    revise_model: str = DEFAULT_REVISE_MODEL,
    sampling_params: Optional[Dict[str, Any]] = None,
    tool_config_path: Optional[str] = None,
    attach_e_images: bool = False,
    experience_max_items: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Returns a summary dict: {n_samples, n_E_final, skill_versions_written, out_skill}.
    """
    _assert_safe_out_path(memory_bank_out)
    os.makedirs(run_dir, exist_ok=True)
    e_lib_dir = os.path.join(run_dir, "E_lib")
    skill_versions_dir = os.path.join(run_dir, "skill_versions")
    adapt_logs = os.path.join(run_dir, "adaptation_logs")
    mining_logs_dir = os.path.join(adapt_logs, "mining")
    rollout_dir = os.path.join(adapt_logs, "rollouts")
    for d in (e_lib_dir, skill_versions_dir, mining_logs_dir, rollout_dir):
        os.makedirs(d, exist_ok=True)

    s0_md = _read_skill(s0_path)

    # ---- initialize E library, retriever (empty), and current skill ---------
    library = ExperienceLibrary(store_dir=e_lib_dir)
    library.load()
    retriever = None  # built lazily once library has entries

    current_skill_path = os.path.join(skill_versions_dir, "skill_v0.md")
    if not os.path.exists(current_skill_path):
        with open(current_skill_path, "w", encoding="utf-8") as f:
            f.write(s0_md)
    current_skill_md = _read_skill(current_skill_path)
    skill_version = 0

    mentor_e = MentorE(skill_md=current_skill_md, model_name=model_name)
    # Align with run_smoke3arm: load default tool_configs.yaml when the
    # caller did not point at a specific one. Passing {} would drop
    # engine-side tool-count caps and let the actor call disabled tools.
    tool_configs = load_tool_configs(tool_config_path) if tool_config_path else load_tool_configs()
    print(f"[online-adapt] ENABLED_TOOLS={os.environ.get('ENABLED_TOOLS')}", flush=True)
    base_sp = load_base_system_prompt()

    args = build_args(
        output_dir=rollout_dir,
        image_folder=image_folder,
        model_name=(model_name or os.environ.get("REASONING_MODEL_NAME", "gpt-4o-2024-11-20")),
        tool_configs=tool_configs,
        rollouts_per_sample=rollouts_per_sample,
    )
    sampling_params = sampling_params or {"temperature": 0.6, "top_p": 1.0, "max_tokens": 8192}

    samples = _load_samples(train_json, max_samples)
    print(f"[online-adapt {bench}] {len(samples)} train samples, refresh every {refresh_every}", flush=True)

    usage_stats: Dict[str, int] = {}
    per_sample_log: List[Dict[str, Any]] = []
    cap_audit_log: List[Dict[str, Any]] = []
    picked_card_ids: set = set()  # cumulative U/T picks across all samples
    t0 = time.time()

    for i, sample in enumerate(samples):
        qid = _sample_qid(sample)
        image_paths = _resolve_image_paths(sample, image_folder)
        sample_rollout_dir = os.path.join(rollout_dir, qid)

        # 1-4) Delegate mentor_e (retrieve + attach E images + mentor call +
        #      compose system prompt + rollouts) to the shared runner. This
        #      keeps train and infer paths in lockstep — any future change to
        #      the mentor_e arm lives in one place (ours/runner.py).
        rollouts = run_sample(
            sample=sample,
            arm=ARM_MENTOR_E,
            base_system_prompt=base_sp,
            skill_md=current_skill_md,
            args=args,
            sampling_params=sampling_params,
            mentor=None,
            image_folder=image_folder,
            seed_base=seed_base,
            mentor_e=mentor_e,
            e_library=library,
            e_retriever=retriever,
            e_top_k=top_k,
            e_attach_images=attach_e_images,
            e_library_dir=e_lib_dir,
        )
        scores = [r.get("accuracy_score", 0.0) for r in rollouts]

        # Read back mentor trace runner just wrote — we need picked_E_ids for
        # usage_stats and the candidate count for the per-sample log.
        mentor_trace = _read_mentor_trace(sample_rollout_dir)
        picked_E_ids = list(mentor_trace.get("picked_E_ids", []) or [])
        picked_card_ids.update(mentor_trace.get("picked_U_ids", []) or [])
        picked_card_ids.update(mentor_trace.get("picked_T_ids", []) or [])
        n_candidates = len(mentor_trace.get("e_candidates", []) or [])
        for eid in picked_E_ids:
            usage_stats[eid] = usage_stats.get(eid, 0) + 1
            usage = library.sidecar.get(eid, {}).setdefault("usage_stats", {})
            usage["hits"] = usage.get("hits", 0) + 1

        # 5) mine lessons from this sample
        try:
            mined = mine_one_sample(
                sample_dir=sample_rollout_dir,
                image_paths=image_paths,
                model_name=mine_model,
            )
        except Exception as e:
            print(f"[mine {qid}] error: {e}", flush=True)
            mined = {"critique": {"lessons": []}}

        # 6) add mined lessons to library
        lessons = (mined.get("critique") or {}).get("lessons", []) or []
        image_relpaths, image_hashes = stage_images(e_lib_dir, image_paths)
        added_eids = []
        for lesson in lessons:
            cue = str(lesson.get("visual_case_cue", "")).strip()
            core = str(lesson.get("lesson", "")).strip()
            if not core or not cue:
                continue  # v1.1 hard rule: both required
            meta = {
                "source_qids": [qid],
                "source_turn_refs": lesson.get("supports", []),
                "source_image_refs": list(image_relpaths),
                "image_hashes": list(image_hashes),
                "skill_version": skill_version,
                "analysis_tags": lesson.get("analysis_tags", []),
                "bench": bench,
                "sample_index": i,
            }
            eid = library.add(visual_case_cue=cue, lesson=core, meta=meta)
            added_eids.append(eid)
        library.save()
        with open(os.path.join(mining_logs_dir, f"{qid}.json"), "w", encoding="utf-8") as f:
            json.dump({"mined": mined, "added_eids": added_eids}, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - t0
        per_sample_log.append({
            "i": i, "qid": qid,
            "n_candidates": n_candidates,
            "picked_E_ids": list(picked_E_ids),
            "scores": scores,
            "lessons_kept": len(added_eids),
            "e_library_size": len(library),
            "elapsed_sec": round(elapsed, 1),
        })
        print(
            f"[{bench} {i+1}/{len(samples)}] qid={qid} scores={scores} "
            f"picked_E={picked_E_ids} +{len(added_eids)} entries "
            f"(lib={len(library)}) elapsed={elapsed:.1f}s",
            flush=True,
        )

        # 7) refresh — strict batch semantics
        #    * Retriever is NEVER lazily rebuilt mid-batch. It only updates
        #      here, at refresh boundaries, so every sample in a given batch
        #      sees the same frozen E_k index. Cold start: batch 1 has
        #      retriever=None, mentor gets no E candidates → picked_E is
        #      always empty in batch 1, no early-entry usage bias.
        #    * Reviser is patch-based: it consumes the CURRENT skill S_k
        #      (not always S_0) and emits ops that become patch k+1.
        #      skill_v{n+1} = compose_skill_b(skill_v{n}, ops).
        #    * patch_log.jsonl accumulates every batch's ops for cross-batch
        #      replay / audit; ID stability is guaranteed because reviser
        #      always sees the actual current state.
        if (i + 1) % refresh_every == 0 or (i + 1) == len(samples):
            if experience_max_items and experience_max_items > 0:
                cap_audit = library.keep_top(experience_max_items)
                if cap_audit["before"] != cap_audit["after"]:
                    library.save()
                    cap_audit["refresh_at_sample"] = i + 1
                    cap_audit["skill_version_before_refresh"] = skill_version
                    cap_audit_log.append(cap_audit)
                    print(
                        f"[refresh cap] kept {cap_audit['after']}/{cap_audit['before']} entries "
                        f"(limit={experience_max_items}, dropped={len(cap_audit['dropped'])})",
                        flush=True,
                    )
            skill_version += 1
            out_skill = os.path.join(skill_versions_dir, f"skill_v{skill_version}.md")
            audit_json = os.path.join(skill_versions_dir, f"reviser_audit_v{skill_version}.json")
            patch_log_path = os.path.join(skill_versions_dir, "patch_log.jsonl")
            try:
                revise_and_save(
                    current_skill_md=current_skill_md,
                    lib=library,
                    usage_stats=usage_stats,
                    out_path=out_skill,
                    model_name=revise_model,
                    audit_json_path=audit_json,
                    patch_log_path=patch_log_path,
                    batch_number=skill_version,
                )
                current_skill_md = _read_skill(out_skill)
                mentor_e = MentorE(skill_md=current_skill_md, model_name=model_name)
                print(f"[refresh v{skill_version}] wrote {out_skill}", flush=True)
            except Exception as e:
                print(f"[refresh v{skill_version} error] {e}", flush=True)
            # Rebuild retriever with the E library frozen at this refresh point.
            # This is the ONLY place retriever is (re)built during the loop.
            try:
                retriever = ExperienceRetriever(
                    entries=library.entries,
                    cache_dir=os.path.join(e_lib_dir, "emb_cache"),
                )
                print(f"[refresh v{skill_version}] retriever rebuilt over {len(library)} entries", flush=True)
            except Exception as e:
                print(f"[retriever rebuild v{skill_version} error] {e}", flush=True)

        # persistent checkpoint
        with open(os.path.join(run_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump({
                "bench": bench,
                "i_completed": i + 1,
                "skill_version": skill_version,
                "usage_stats": usage_stats,
                "e_library_size": len(library),
                "experience_max_items": experience_max_items,
                "cap_audit_log": cap_audit_log,
                "elapsed_sec": time.time() - t0,
            }, f, ensure_ascii=False, indent=2)

    # ---- prune: retire v0 cards never picked/edited across the full run ------
    from .skill_reviser import _remove_card_by_id  # noqa: avoid circular at top
    v0_path = os.path.join(skill_versions_dir, "skill_v0.md")
    v0_card_ids = set(re.findall(r"^### ([UT]-\d+)", _read_skill(v0_path), re.MULTILINE))
    edited_card_ids: set = set()
    patch_log_path = os.path.join(skill_versions_dir, "patch_log.jsonl")
    if os.path.exists(patch_log_path):
        with open(patch_log_path, "r", encoding="utf-8") as f:
            for line in f:
                for op in json.loads(line).get("ops", []):
                    if op.get("op", "").startswith("edit"):
                        edited_card_ids.add(op.get("card_id"))
    dead_v0 = sorted(v0_card_ids - picked_card_ids - edited_card_ids)
    if dead_v0:
        pruned_md = current_skill_md
        for cid in dead_v0:
            pruned_md = _remove_card_by_id(pruned_md, cid)
        skill_version += 1
        pruned_path = os.path.join(skill_versions_dir, f"skill_v{skill_version}.md")
        with open(pruned_path, "w", encoding="utf-8") as f:
            f.write(pruned_md)
        current_skill_md = pruned_md
        retire_ops = [{"op": "retire", "card_id": cid,
                       "reason": "v0 card never picked/edited in full run"} for cid in dead_v0]
        with open(patch_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"batch_number": skill_version,
                                "created_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "ops": retire_ops,
                                "consolidation_summary": f"auto-prune: retired {len(dead_v0)} v0 cards with 0 picks/edits: {dead_v0}"},
                               ensure_ascii=False) + "\n")
        print(f"[prune] retired {len(dead_v0)} dead v0 cards: {dead_v0} → skill_v{skill_version}", flush=True)
    else:
        print("[prune] no dead v0 cards to retire", flush=True)

    # ---- publish final skill to memory_bank ---------------------------------
    if memory_bank_out:
        os.makedirs(os.path.dirname(memory_bank_out), exist_ok=True)
        final_skill_path = os.path.join(skill_versions_dir, f"skill_v{skill_version}.md")
        if os.path.exists(final_skill_path):
            with open(final_skill_path, "r", encoding="utf-8") as f:
                final_md = f.read()
            with open(memory_bank_out, "w", encoding="utf-8") as f:
                f.write(final_md)
            print(f"[published] {memory_bank_out}", flush=True)

    return {
        "bench": bench,
        "n_samples": len(samples),
        "n_E_final": len(library),
        "experience_max_items": experience_max_items,
        "cap_events": len(cap_audit_log),
        "skill_versions_written": skill_version,
        "out_skill": memory_bank_out,
        "elapsed_sec": time.time() - t0,
    }


# ---------------- CLI ----------------------------------------------------

def _parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True)
    p.add_argument("--train-json", required=True)
    p.add_argument("--image-folder", required=True)
    p.add_argument("--s0-skill", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--memory-bank-out", required=True)
    p.add_argument("--refresh-every", type=int, default=25)
    p.add_argument("--rollouts-per-sample", type=int, default=2)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--model-name", default=None,
                   help="actor / mentor model name; defaults to $REASONING_MODEL_NAME")
    p.add_argument("--mine-model", default=DEFAULT_MINE_MODEL)
    p.add_argument("--revise-model", default=DEFAULT_REVISE_MODEL)
    p.add_argument("--tool-config-path", default=None)
    p.add_argument("--attach-e-images", action="store_true", default=False,
                   help="Attach top-K E candidates' source images to mentor VLM input (opt-in, default off)")
    p.add_argument("--experience-max-items", type=int, default=None)
    return p.parse_args()


def main():
    args = _parse_args()
    summary = run_online_adaptation(
        bench=args.bench,
        train_json=args.train_json,
        image_folder=args.image_folder,
        s0_path=args.s0_skill,
        run_dir=args.run_dir,
        memory_bank_out=args.memory_bank_out,
        refresh_every=args.refresh_every,
        rollouts_per_sample=args.rollouts_per_sample,
        top_k=args.top_k,
        max_samples=args.max_samples,
        seed_base=args.seed_base,
        model_name=args.model_name,
        mine_model=args.mine_model,
        revise_model=args.revise_model,
        tool_config_path=args.tool_config_path,
        attach_e_images=args.attach_e_images,
        experience_max_items=args.experience_max_items,
    )
    print("[online-adapt done]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
