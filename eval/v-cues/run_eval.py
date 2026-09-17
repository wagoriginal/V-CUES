
"""Run direct, tool-enabled, and mentor-assisted evaluation arms."""

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

_REPO_ROOT = os.path.abspath(os.path.dirname(__file__) + "/../../")
_EVAL_DIR = os.path.join(_REPO_ROOT, "eval")
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

os.environ.setdefault("ENABLED_TOOLS", "web_search, image_search, visit, code_interpreter")

from v_cues.mentor.mentor_e import MentorE  # noqa: E402
from v_cues.experience_v1.library import ExperienceLibrary  # noqa: E402
from v_cues.experience_v1.retriever import ExperienceRetriever  # noqa: E402
from v_cues.runner import (  # noqa: E402
    ARM_DIRECT,
    ARM_MENTOR_E,
    ARM_WITH_TOOLS,
    _ARM_ALIASES,
    build_args,
    load_base_system_prompt,
    load_tool_configs,
    run_sample,
)
from v_cues.skill_lib import read_skill_md  # noqa: E402


DATA_PATH = os.path.join(_REPO_ROOT, "benchmark/MMSearchPlus/smoke8.json")
IMAGES_DIR = os.path.join(_REPO_ROOT, "benchmark/MMSearchPlus/images")
SKILL_MD_PATH = os.path.join(
    _REPO_ROOT, "memory_bank/default_skill/SKILL.md"
)


def _pass_at_k(scores, k):
    n_correct = sum(1 for s in scores if s == 1.0)
    n = len(scores)
    if n == 0 or k > n:
        return 0.0
    from math import comb
    if n_correct >= n:
        return 1.0
    return 1.0 - comb(n - n_correct, k) / comb(n, k)


def process_one(sample, arm, args, skill_md, base_sp, sampling_params,
                mentor, image_folder, seed_base,
                mentor_e=None, e_library=None, e_retriever=None, e_top_k=3,
                e_attach_images=False, e_library_dir=None):
    qid = sample.get("doc_id", "N/A")
    t0 = time.time()
    try:
        rollouts = run_sample(
            sample=sample,
            arm=arm,
            base_system_prompt=base_sp,
            skill_md=skill_md,
            args=args,
            sampling_params=sampling_params,
            mentor=mentor,
            image_folder=image_folder,
            seed_base=seed_base,
            mentor_e=mentor_e,
            e_library=e_library,
            e_retriever=e_retriever,
            e_top_k=e_top_k,
            e_attach_images=e_attach_images,
            e_library_dir=e_library_dir,
        )
    except Exception as e:
        traceback.print_exc()
        return {
            "question_id": qid,
            "arm": arm,
            "error": str(e),
            "scores": [],
            "elapsed_sec": time.time() - t0,
        }
    scores = [r.get("accuracy_score", 0.0) for r in rollouts]
    finals = [r.get("final_answer", "") for r in rollouts]
    return {
        "question_id": qid,
        "arm": arm,
        "scores": scores,
        "final_answers": finals,
        "ground_truth": sample.get("solution", ""),
        "pass_at_1": _pass_at_k(scores, 1),
        "pass_at_2": _pass_at_k(scores, min(2, len(scores))) if scores else 0.0,
        "elapsed_sec": time.time() - t0,
    }


def run_arm(arm, samples, base_sp, skill_md, out_dir, workers,
            model_name, image_folder, tool_configs,
            rollouts_per_sample, seed_base, sampling_params,
            image_search_max_calls, web_search_max_calls,
            e_library=None, e_retriever=None, e_top_k=3,
            e_attach_images=False, e_library_dir=None,
            max_turns=20):
    arm_dir = os.path.join(out_dir, arm)
    os.makedirs(arm_dir, exist_ok=True)

    args = build_args(
        output_dir=arm_dir,
        image_folder=image_folder,
        model_name=model_name,
        tool_configs=tool_configs,
        rollouts_per_sample=rollouts_per_sample,
        image_search_max_calls=image_search_max_calls,
        web_search_max_calls=web_search_max_calls,
        max_turns=max_turns,
    )
    mentor = None
    mentor_e = MentorE(
        skill_md=skill_md,
        sampling={"temperature": 0.2, "top_p": 0.9, "max_tokens": 2048},
    ) if arm == ARM_MENTOR_E else None

    print(f"\n[arm={arm}] {len(samples)} samples × {rollouts_per_sample} rollouts, workers={workers}", flush=True)

    results = []
    results_path = os.path.join(arm_dir, "results.jsonl")
    open(results_path, "w").close()

    with ThreadPoolExecutor(max_workers=workers) as exe:
        futures = {
            exe.submit(
                process_one, s, arm, args, skill_md, base_sp,
                sampling_params, mentor, image_folder, seed_base,
                mentor_e, e_library, e_retriever, e_top_k,
                e_attach_images, e_library_dir,
            ): s.get("doc_id")
            for s in samples
        }
        for i, fut in enumerate(as_completed(futures)):
            r = fut.result()
            results.append(r)
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            p1 = r.get("pass_at_1", 0.0)
            p2 = r.get("pass_at_2", 0.0)
            print(
                f"  [{i+1}/{len(samples)}] {r['question_id']} arm={arm} "
                f"p@1={p1:.2f} p@2={p2:.2f} scores={r.get('scores')} "
                f"t={r.get('elapsed_sec', 0):.0f}s",
                flush=True,
            )

    summary = {
        "arm": arm,
        "n_samples": len(results),
        "rollouts_per_sample": rollouts_per_sample,
        "avg_pass_at_1": sum(r.get("pass_at_1", 0.0) for r in results) / max(1, len(results)),
        "avg_pass_at_2": sum(r.get("pass_at_2", 0.0) for r in results) / max(1, len(results)),
        "n_any_correct": sum(1 for r in results if any(s == 1.0 for s in r.get("scores", []))),
        "per_sample_pass_at_2": {r["question_id"]: r.get("pass_at_2", 0.0) for r in results},
    }
    with open(os.path.join(arm_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[arm={arm}] avg_pass@1={summary['avg_pass_at_1']:.3f} "
          f"avg_pass@2={summary['avg_pass_at_2']:.3f} "
          f"any_correct={summary['n_any_correct']}/{len(results)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--skill-md", default=SKILL_MD_PATH)
    parser.add_argument("--image-folder", default=IMAGES_DIR)
    parser.add_argument(
        "--arms", default=f"{ARM_DIRECT},{ARM_WITH_TOOLS},{ARM_MENTOR_E}",
        help=f"comma-separated arms; valid: {ARM_DIRECT},{ARM_WITH_TOOLS},{ARM_MENTOR_E} (alias: noskill→{ARM_WITH_TOOLS})",
    )
    parser.add_argument("--rollouts", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--image-search-max-calls", type=int, default=5,
                        help="XSkill-aligned cap (script value 5, argparse default 3)")
    parser.add_argument("--web-search-max-calls", type=int, default=7,
                        help="XSkill-aligned cap (script value 7, argparse default 5)")
    parser.add_argument("--e-library-dir", default=None,
                        help="Dir containing E.json + embeddings/. Required if 'mentor_e' is in --arms.")
    parser.add_argument("--e-top-k", type=int, default=3,
                        help="Top-K E candidates to retrieve per sample (mentor_e arm only)")
    parser.add_argument("--e-attach-images", action="store_true", default=False,
                        help="Attach top-K E candidates' source images to mentor VLM input (opt-in, default off)")
    args_cli = parser.parse_args()

    arms_list = [
        _ARM_ALIASES.get(a.strip(), a.strip())
        for a in args_cli.arms.split(",") if a.strip()
    ]
    if ARM_MENTOR_E in arms_list and not args_cli.e_library_dir:
        print(f"ERROR: --e-library-dir is required when --arms includes {ARM_MENTOR_E}", file=sys.stderr)
        sys.exit(1)

    model_name = os.environ.get("REASONING_MODEL_NAME")
    if not model_name:
        print("ERROR: REASONING_MODEL_NAME env var not set", file=sys.stderr)
        sys.exit(1)

    os.environ["JUDGE_PROTOCOL"] = "vdr"
    protocol = "vdr"

    with open(args_cli.data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    base_sp = load_base_system_prompt()
    skill_md = read_skill_md(args_cli.skill_md)
    tool_configs = load_tool_configs()

    e_library = None
    e_retriever = None
    if args_cli.e_library_dir:
        e_library = ExperienceLibrary(args_cli.e_library_dir)
        e_library.load()
        if e_library.entries:
            e_retriever = ExperienceRetriever(
                entries=e_library.entries,
                cache_dir=os.path.join(args_cli.e_library_dir, "emb_cache"),
            )
            print(f"[E] loaded {len(e_library)} entries from {args_cli.e_library_dir} + retriever ready", flush=True)
        else:
            print(f"[E] WARNING: no entries in {args_cli.e_library_dir}; mentor_e arm will retrieve 0 candidates", flush=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args_cli.run_name or f"method_eval_{ts}"
    out_dir = os.path.join(_REPO_ROOT, "output", run_name)
    os.makedirs(out_dir, exist_ok=True)

    sampling_params = {
        "temperature": args_cli.temperature,
        "top_p": args_cli.top_p,
        "max_tokens": args_cli.max_tokens,
    }

    print("=" * 72)
    print(f"  the method v1 — 3-arm eval driver")
    print(f"  Data      : {args_cli.data_path} ({len(samples)} samples)")
    print(f"  Skill md  : {args_cli.skill_md} ({len(skill_md)} chars)")
    if args_cli.e_library_dir:
        print(f"  E library : {args_cli.e_library_dir} ({len(e_library) if e_library else 0} entries) top_k={args_cli.e_top_k} attach_images={args_cli.e_attach_images}")
    print(f"  Model     : {model_name}")
    print(f"  Judge     : JUDGE_PROTOCOL={protocol}")
    print(f"  Rollouts  : {args_cli.rollouts}")
    print(f"  Arms      : {args_cli.arms}")
    print(f"  ENABLED_TOOLS: {os.environ.get('ENABLED_TOOLS')}")
    print(f"  Knobs     : max_turns=20 max_images=100 max_total_tokens=32768 image_search_max_calls={args_cli.image_search_max_calls} web_search_max_calls={args_cli.web_search_max_calls} (XSkill-aligned)")
    print(f"  Out       : {out_dir}")
    print("=" * 72)

    arm_summaries = {}
    for arm in arms_list:
        prev_fc_env = os.environ.get("ENABLE_FUNCTION_CALLING")
        if arm == ARM_DIRECT:
            arm_base_sp = load_base_system_prompt(system_prompt_key="direct_cot")
            arm_max_turns = 1
            os.environ["ENABLE_FUNCTION_CALLING"] = "false"
        else:
            arm_base_sp = base_sp
            arm_max_turns = 20
            if prev_fc_env is not None and prev_fc_env.lower() in ("false", "0", "no", "off"):
                os.environ.pop("ENABLE_FUNCTION_CALLING", None)
        try:
            arm_summaries[arm] = run_arm(
                arm=arm,
                samples=samples,
                base_sp=arm_base_sp,
                skill_md=skill_md,
                out_dir=out_dir,
                workers=args_cli.workers,
                model_name=model_name,
                image_folder=args_cli.image_folder,
                tool_configs=tool_configs,
                rollouts_per_sample=args_cli.rollouts,
                seed_base=args_cli.seed_base,
                sampling_params=sampling_params,
                image_search_max_calls=args_cli.image_search_max_calls,
                web_search_max_calls=args_cli.web_search_max_calls,
                e_library=e_library,
                e_retriever=e_retriever,
                e_top_k=args_cli.e_top_k,
                e_attach_images=args_cli.e_attach_images,
                e_library_dir=args_cli.e_library_dir,
                max_turns=arm_max_turns,
            )
        finally:
            if prev_fc_env is None:
                os.environ.pop("ENABLE_FUNCTION_CALLING", None)
            else:
                os.environ["ENABLE_FUNCTION_CALLING"] = prev_fc_env

    top_summary = {
        "run_name": run_name,
        "arms": arm_summaries,
        "judge_protocol": protocol,
        "model_name": model_name,
        "data_path": args_cli.data_path,
        "skill_md_path": args_cli.skill_md,
        "e_library_dir": args_cli.e_library_dir,
        "e_library_size": len(e_library) if e_library else 0,
        "e_top_k": args_cli.e_top_k if args_cli.e_library_dir else None,
        "e_attach_images": args_cli.e_attach_images if args_cli.e_library_dir else None,
        "rollouts_per_sample": args_cli.rollouts,
    }
    with open(os.path.join(out_dir, "arm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(top_summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"  {len(arm_summaries)}-arm summary")
    print("=" * 72)
    for arm, s in arm_summaries.items():
        print(f"  {arm:26s}  p@1={s['avg_pass_at_1']:.3f}  p@2={s['avg_pass_at_2']:.3f}  "
              f"any_correct={s['n_any_correct']}/{s['n_samples']}")


if __name__ == "__main__":
    main()
