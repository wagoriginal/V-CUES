"""Three-stage motivation analysis pipeline."""
import json, os, base64, glob, re, requests, sys, time, hashlib
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent


def _ensure_chat_completions(ep: str) -> str:
    ep = (ep or "https://api.openai.com/v1").rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    return ep + "/chat/completions"


API_ENDPOINT = _ensure_chat_completions(
    os.environ.get("MOTIVATION_ANALYSIS_END_POINT") or os.environ.get("VERIFIER_END_POINT")
)
API_KEY = os.environ.get("MOTIVATION_ANALYSIS_API_KEY", "") or os.environ.get("VERIFIER_API_KEY", "")
MODEL = os.environ.get("MOTIVATION_ANALYSIS_MODEL_NAME", "") or os.environ.get("VERIFIER_MODEL_NAME", "gpt-4o-mini")

BASE_DIR = os.environ.get("MOTIVATION_BASE_DIR", str(_REPO_ROOT / "output" / "baseline" / "with_tools"))
CACHE_DIR = os.environ.get("MOTIVATION_CACHE_DIR", str(_THIS_DIR / "motivation_analysis_cache"))

MAX_RETRIES = 3
RETRY_BASE_DELAY = 5


# ============================================================
# Utility
# ============================================================

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def image_media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext.lstrip("."), "image/jpeg")


def natural_sort_key(s: str):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]


def clean_question(q: str) -> str:
    return re.sub(r'<image>\s*\n?', '', q).strip()


def call_api(system: str, user_content: list, max_tokens: int = 4000) -> Tuple[str, dict]:
    if not API_KEY:
        raise RuntimeError("MOTIVATION_ANALYSIS_API_KEY or VERIFIER_API_KEY environment variable not set")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content}
        ],
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(API_ENDPOINT, headers=headers, json=payload, timeout=180)
            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage", {})
                answer = data["choices"][0]["message"]["content"]
                return answer, usage
            elif resp.status_code in (429, 500, 502, 503, 504):
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"    [RETRY] HTTP {resp.status_code}, waiting {delay}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)
            else:
                raise RuntimeError(f"API error {resp.status_code}: {resp.text[:300]}")
        except requests.exceptions.Timeout:
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"    [RETRY] Timeout, waiting {delay}s (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(delay)
        except requests.exceptions.ConnectionError:
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"    [RETRY] Connection error, waiting {delay}s (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(delay)

    raise RuntimeError(f"API failed after {MAX_RETRIES} retries")


def find_failed_rollouts(base_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """Find all (sample_id, rollout_0) pairs where accuracy_score == 0."""
    failed = []
    for sample_dir in sorted(os.listdir(base_dir)):
        if not sample_dir.startswith("mmsp_"):
            continue
        sample_path = os.path.join(base_dir, sample_dir)
        if not os.path.isdir(sample_path):
            continue
        mf = os.path.join(sample_path, "rollout_0", "metrics.json")
        if os.path.exists(mf):
            m = json.load(open(mf))
            if m.get("accuracy_score", 0) == 0:
                failed.append((sample_dir, "rollout_0"))
        if limit and len(failed) >= limit:
            break
    return failed[:limit] if limit else failed


def load_sample(sample_id: str, rollout: str = "rollout_0", base_dir: str = None) -> Dict[str, Any]:
    bd = base_dir or BASE_DIR
    rollout_dir = os.path.join(bd, sample_id, rollout)
    traj_path = os.path.join(rollout_dir, "traj.jsonl")

    with open(traj_path) as fh:
        lines = fh.readlines()

    meta = json.loads(lines[0])
    entries = [json.loads(line) for line in lines[1:]]

    img_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    orig_images = []
    for ext in img_exts:
        orig_images.extend(glob.glob(os.path.join(rollout_dir, f"original_image{ext}")))
        orig_images.extend(glob.glob(os.path.join(rollout_dir, f"original_image_*{ext}")))
    orig_images = sorted(set(orig_images), key=lambda p: natural_sort_key(os.path.basename(p)))

    tool_images = []
    for ext in img_exts:
        tool_images.extend(glob.glob(os.path.join(rollout_dir, f"tool_image_*{ext}")))
    tool_images = sorted(set(tool_images), key=lambda p: natural_sort_key(os.path.basename(p)))

    metrics_path = os.path.join(rollout_dir, "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}

    return {
        "sample_id": sample_id,
        "rollout": rollout,
        "question": clean_question(meta["initial_prompt"]),
        "ground_truth": meta["ground_truth"],
        "entries": entries,
        "orig_images": orig_images,
        "tool_images": tool_images,
        "metrics": metrics,
        "rollout_dir": rollout_dir,
    }


def render_trajectory_text(entries: List[dict]) -> str:
    lines = []
    tool_img_idx = 0
    for entry in entries:
        turn = entry.get("turn_idx", "?")
        if "text_output" in entry:
            text = entry["text_output"].strip()
            if text:
                lines.append(f"[Turn {turn} - Reasoning]\n{text}")
        elif "tool_call" in entry:
            tc = entry["tool_call"]
            tool_name = tc.get("tool_name", "unknown")
            params = json.dumps(tc.get("parameters", {}), ensure_ascii=False)
            result = tc.get("result", "")
            if len(params) > 600:
                params = params[:600] + "..."
            if len(result) > 2000:
                head = result[:1200]
                tail = result[-600:]
                result = f"{head}\n... [truncated {len(result)-1800} chars] ...\n{tail}"
            lines.append(f"[Turn {turn} - Tool: {tool_name}]\nParameters: {params}\nResult: {result}")
        elif "tool_image" in entry:
            tool_img_idx += 1
            lines.append(f"[Turn {turn} - Tool produced image #{tool_img_idx}]")
    return "\n\n".join(lines)


def parse_json_output(text: str) -> Dict[str, Any]:
    """Robustly parse JSON from model output (handles markdown fences)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def compute_cue_metrics(atlas_output: str, audit_output: str) -> Dict[str, Any]:
    """Deterministically compute cue utilization metrics from A2 atlas + C audit."""
    try:
        atlas = parse_json_output(atlas_output) if isinstance(atlas_output, str) else atlas_output
        audit = parse_json_output(audit_output) if isinstance(audit_output, str) else audit_output
    except (json.JSONDecodeError, TypeError):
        return {}

    ref_ids = [c["cue_id"] for c in atlas.get("visual_cues", [])]
    usage_map = {u["cue_id"]: u["status"] for u in audit.get("cue_usage", [])}

    n_rel = len(ref_ids)
    n_app = sum(1 for cid in ref_ids if usage_map.get(cid) == "used_appropriately")
    n_mis = sum(1 for cid in ref_ids if usage_map.get(cid) == "used_inappropriately")
    n_unused = n_rel - n_app - n_mis

    return {
        "reference_cue_count": n_rel,
        "appropriately_used_cue_count": n_app,
        "inappropriately_used_cue_count": n_mis,
        "not_used_cue_count": n_unused,
        "cue_utilization": (n_app + n_mis) / n_rel if n_rel else None,
        "effective_cue_utilization": n_app / n_rel if n_rel else None,
        "cue_misuse_rate": n_mis / (n_app + n_mis) if (n_app + n_mis) else None,
    }


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


def load_cache(sample_id: str, stage: str, prompt_sig: str = "") -> Optional[str]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{sample_id}_{stage}.json")
    if os.path.exists(cache_file):
        data = json.load(open(cache_file))
        if prompt_sig and data.get("prompt_hash", "") != prompt_sig:
            return None
        return data["output"]
    return None


def save_cache(sample_id: str, stage: str, output: str, prompt_sig: str = ""):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{sample_id}_{stage}.json")
    with open(cache_file, "w") as f:
        json.dump({"sample_id": sample_id, "stage": stage, "output": output,
                   "prompt_hash": prompt_sig, "model": MODEL}, f, ensure_ascii=False)


# ============================================================
# Stage A1: Blind Visual Cue Discovery
# ============================================================

STAGE_A1_SYSTEM = """You are an expert visual analyst. Given an image and a question, identify all visual cues in the image that are potentially relevant to answering the question.

Rules:
- Only report cues that are genuinely visible in the image.
- Organize by semantic units (don't split one visual object into many micro-details).
- For each cue, describe what is visible and why it might relate to the question.
- Do NOT attempt to answer the question yourself.
- For multi-image inputs, include one GLOBAL_IMAGE entry per image (GLOBAL_IMAGE_1, GLOBAL_IMAGE_2, etc.). For single-image inputs, use GLOBAL_IMAGE.
- GLOBAL_IMAGE represents the full image as a single visual entity suitable for reverse image search.

Output valid JSON:
{
  "candidate_cues": [
    {
      "cue_id": "C1",
      "description": "what is visible",
      "location": "where in the image",
      "potential_relevance": "why this might help answer the question"
    },
    {
      "cue_id": "GLOBAL_IMAGE",
      "description": "the full image as a single visual representation",
      "location": "entire image",
      "potential_relevance": "could be used for reverse image search to identify the depicted scene/event/object"
    }
  ],
  "atlas_quality": "high | medium | low",
  "atlas_quality_reason": "brief reason for quality assessment"
}

Atlas quality reflects whether the visible content can be reliably described, NOT whether the image directly contains the final answer. Most knowledge-intensive tasks require external retrieval precisely because the answer is not in the image — that does not make the atlas low quality. Set atlas_quality to "low" ONLY when severe image degradation (blur, extreme low-res, corruption) prevents reliable cue identification."""


STAGE_A2_SYSTEM = """You are an expert visual analyst reviewing candidate visual cues for task relevance. Given:
- The original image and question
- Previously identified candidate cues (from Stage A1)
- The reference answer

Your job: filter out irrelevant cues and annotate what each relevant cue can reasonably support.

Important rules:
- Do NOT assign importance labels (critical/useful/weak). Every cue that survives filtering is simply "relevant to the task."
- Be precise about what each cue SUPPORTS vs what it DOES NOT support. Avoid hindsight: judge by what a competent observer would infer WITHOUT the reference answer.
- GLOBAL_IMAGE is always preserved: it represents the full image usable for reverse image search.
- Remove any cue from A1 that is genuinely irrelevant to the question. Mark removed cues with status "irrelevant".
- The reference answer is used ONLY to clarify the requested target and review the roles of cues already identified in A1. Do NOT infer or add visual details solely because they are consistent with the reference answer.
- You may ONLY: (a) preserve an A1 cue, (b) remove an A1 cue as irrelevant, (c) refine a cue's role description. If you must add a cue not in A1, mark it with "source": "added_in_a2" and provide "visibility_justification" explaining why it was missed by A1.

Output valid JSON:
{
  "question_target": "what information the question asks for",
  "visual_cues": [
    {
      "cue_id": "C1",
      "description": "what is visible",
      "location": "where in the image",
      "reasonable_role": "how this cue could legitimately help answer the question",
      "misleading_use": "how this cue could be misinterpreted leading to wrong answers"
    },
    {
      "cue_id": "GLOBAL_IMAGE",
      "description": "the complete original image",
      "location": "entire image",
      "reasonable_role": "reverse-image-search input to locate the depicted instance",
      "misleading_use": ""
    }
  ],
  "removed_cues": [
    {"cue_id": "C4", "reason": "not relevant to the question"}
  ],
  "remaining_information": "what still needs to be found externally after using visual cues"
}"""


# ============================================================
# Stage C: Outcome-Blind Visual Cue Usage Audit
# ============================================================

STAGE_C_SYSTEM = """You are an expert visual-information analyst. You will audit how an AI search agent used (or did not use) the available visual cues from a reference atlas during its trajectory.

IMPORTANT: You are auditing visual-cue usage, NOT evaluating answer correctness. Do not infer that the trajectory failed or succeeded. Do not judge the final answer quality.

## Core principle
A cue counts as USED if it meaningfully entered the agent's reasoning process and influenced an intermediate judgment, hypothesis, retrieval strategy, candidate selection, verification step, or final answer construction.

Do NOT restrict "used" to explicit search queries. A cue may be used through direct visual reasoning, candidate narrowing, result filtering, or answer justification without ever being turned into a query string.

## Cue Status Rules
Each reference cue from the atlas gets exactly one status:

- "used_appropriately": the cue entered the reasoning chain and contributed positively. This includes, but is not limited to, helping the agent form a correct hypothesis, narrow candidates, choose a suitable tool/strategy, filter noisy search results, verify a retrieved candidate, or justify an answer in a way that is faithful to the cue.

- "used_inappropriately": the cue entered the reasoning chain, but it was misread, overinterpreted, incorrectly linked to an entity/event, or otherwise pushed the agent toward a wrong intermediate judgment, wrong retrieval direction, wrong verification, or wrong answer construction.

- "not_used": the cue did not meaningfully enter the reasoning chain. Mere existence in the image is not enough. A fleeting mention or generic scene description does NOT count as used unless the cue is subsequently incorporated into the agent's reasoning or answer path.

## Important clarifications
- If the agent explicitly invokes a cue when forming a hypothesis, narrowing candidates, interpreting search results, or supporting an answer, that generally counts as USED even if no tool call follows.
- If a cue is mentioned and the later reasoning continues along that same interpretation without rejecting it, treat the cue as having influenced the process.
- Do NOT mark a cue as "used_inappropriately" merely because it did not become a query or explicit verification step. Lack of external operationalization alone is NOT misuse.
- Cropping, OCR, or image search counts as engagement with a cue, but tool use alone does not determine whether the cue was used appropriately or inappropriately.
- Using the full original image for reverse image search = GLOBAL_IMAGE is used appropriately as a retrieval starting point unless the image is clearly used to support a wrong candidate or wrong interpretation.
- Multiple cues may jointly support the same inference. Do not require one cue to be the sole decisive cause.

## Sufficiency Judgment
After marking all cues, make three holistic judgments:
- `cue_basis_sufficient_for_targeted_retrieval`: Did the agent use visual cues to construct a targeted retrieval or reasoning strategy that exploited image-specific details beyond the question text alone?
- `material_cue_omission`: Did the agent fail to use a cue whose omission materially blocked task progress?
- `fixated_on_single_cue`: Did the agent over-rely on one ambiguous cue while ignoring other available cues that could have disambiguated or verified the interpretation?

## Output Format
Output ONLY valid JSON (no markdown fences, no commentary):
{
  "cue_usage": [
    {
      "cue_id": "C1",
      "status": "used_appropriately | used_inappropriately | not_used",
      "first_use_turn": null,
      "usage_description": "how the agent engaged with this cue",
      "evidence": "specific trajectory turns/actions"
    }
  ],
  "cue_basis_sufficient_for_targeted_retrieval": true,
  "material_cue_omission": false,
  "fixated_on_single_cue": false,
  "cue_usage_note": "1-2 sentence summary of overall cue engagement pattern"
}

Do NOT compute cue counts or utilization metrics — those will be calculated programmatically."""




_A1_SIG = _prompt_hash(STAGE_A1_SYSTEM)
_A2_SIG = _prompt_hash(STAGE_A2_SYSTEM)


def run_stage_a1(sample: Dict[str, Any]) -> str:
    cached = load_cache(sample["sample_id"], "a1", _A1_SIG)
    if cached:
        print(f"    [A1] cached")
        return cached

    content = []
    content.append({"type": "text", "text": f"## Question\n{sample['question']}\n\n## Image(s)"})
    for img_path in sample["orig_images"]:
        mt = image_media_type(img_path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{encode_image(img_path)}"}})

    answer, usage = call_api(STAGE_A1_SYSTEM, content)
    print(f"    [A1] tokens: {usage.get('total_tokens', '?')}")

    # Retry only on JSON parse failure, not on atlas_quality=low
    try:
        parse_json_output(answer)
    except json.JSONDecodeError:
        print(f"    [A1] JSON parse failed, retrying once...")
        answer2, usage2 = call_api(STAGE_A1_SYSTEM, content)
        print(f"    [A1 retry] tokens: {usage2.get('total_tokens', '?')}")
        try:
            parse_json_output(answer2)
            answer = answer2
        except json.JSONDecodeError:
            pass

    save_cache(sample["sample_id"], "a1", answer, _A1_SIG)
    return answer


def run_stage_a2(sample: Dict[str, Any], a1_output: str) -> str:
    cached = load_cache(sample["sample_id"], "a2", _A2_SIG)
    if cached:
        print(f"    [A2] cached")
        return cached

    content = []
    content.append({"type": "text", "text": f"## Question\n{sample['question']}\n\n## Reference Answer\n{sample['ground_truth']}\n\n## Candidate Cues from Stage A1\n{a1_output}\n\n## Image(s)"})
    for img_path in sample["orig_images"]:
        mt = image_media_type(img_path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{encode_image(img_path)}"}})

    answer, usage = call_api(STAGE_A2_SYSTEM, content)
    print(f"    [A2] tokens: {usage.get('total_tokens', '?')}")

    # Retry on JSON parse failure
    try:
        parse_json_output(answer)
    except json.JSONDecodeError:
        print(f"    [A2] JSON parse failed, retrying once...")
        answer2, usage2 = call_api(STAGE_A2_SYSTEM, content)
        print(f"    [A2 retry] tokens: {usage2.get('total_tokens', '?')}")
        try:
            parse_json_output(answer2)
            answer = answer2
        except json.JSONDecodeError:
            pass

    save_cache(sample["sample_id"], "a2", answer, _A2_SIG)
    return answer


def _build_trajectory_content(sample: Dict[str, Any], a2_output: str) -> list:
    """Build multimodal content array for Stage C (outcome-blind, no GT)."""
    full_traj_text = render_trajectory_text(sample["entries"])

    text_parts = [f"## Question\n{sample['question']}"]
    text_parts.append(f"\n## Reference Visual Cue Atlas\n{a2_output}")
    text_parts.append(f"\n## Complete Agent Trajectory\n{full_traj_text}")
    text_parts.append(f"\n## Original Image(s)")

    content = [{"type": "text", "text": "\n".join(text_parts)}]

    for img_path in sample["orig_images"]:
        mt = image_media_type(img_path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{encode_image(img_path)}"}})

    if sample["tool_images"]:
        tool_img_turns = {}
        ti_idx = 0
        for entry in sample["entries"]:
            if "tool_image" in entry:
                ti_idx += 1
                tool_img_turns[ti_idx] = entry.get("turn_idx", "?")
        content.append({"type": "text", "text": "\n## Tool-generated images (in trajectory order)"})
        for i, img_path in enumerate(sample["tool_images"], 1):
            turn_label = tool_img_turns.get(i, "?")
            content.append({"type": "text", "text": f"Tool image #{i} (produced at Turn {turn_label})"})
            mt = image_media_type(img_path)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{encode_image(img_path)}"}})

    return content


def run_stage_c(sample: Dict[str, Any], a2_output: str) -> str:
    """Stage C: outcome-blind cue usage audit. No GT, no verdict."""
    content = _build_trajectory_content(sample, a2_output)
    answer, usage = call_api(STAGE_C_SYSTEM, content)
    print(f"    [C]  tokens: {usage.get('total_tokens', '?')}")
    return answer




# ============================================================
# Pipeline
# ============================================================

def run_pipeline(sample_id: str, rollout: str = "rollout_0", base_dir: str = None,
                 is_success: Optional[bool] = None) -> Dict[str, Any]:
    sample = load_sample(sample_id, rollout, base_dir)
    success = is_success if is_success is not None else (sample["metrics"].get("accuracy_score", 0) > 0)
    label = "success" if success else "failed"
    print(f"  Question: {sample['question'][:80]}...")
    print(f"  GT: {sample['ground_truth'][:80]}")
    print(f"  Images: {len(sample['orig_images'])} orig, {len(sample['tool_images'])} tool")
    print(f"  Trajectory: {len(sample['entries'])} entries | {label}")

    # Stage A1 (cached per qid)
    a1 = run_stage_a1(sample)
    time.sleep(1)

    # Stage A2 (cached per qid)
    a2 = run_stage_a2(sample, a1)
    time.sleep(1)

    # Stage C: outcome-blind cue audit (all rollouts)
    c = run_stage_c(sample, a2)
    cue_metrics = compute_cue_metrics(a2, c)

    return {
        "sample_id": sample_id,
        "rollout": rollout,
        "success": success,
        "question": sample["question"],
        "ground_truth": sample["ground_truth"],
        "stage_a1": a1,
        "stage_a2": a2,
        "stage_c": c,
        "cue_metrics": cue_metrics,
    }




def find_all_rollouts(base_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str, bool]]:
    """Find all (sample_id, rollout_0, is_success) tuples. Only rollout_0 per sample."""
    rollouts = []
    for sample_dir in sorted(os.listdir(base_dir)):
        if not sample_dir.startswith("mmsp_"):
            continue
        sample_path = os.path.join(base_dir, sample_dir)
        if not os.path.isdir(sample_path):
            continue
        mf = os.path.join(sample_path, "rollout_0", "metrics.json")
        if os.path.exists(mf):
            m = json.load(open(mf))
            success = m.get("accuracy_score", 0) > 0
            rollouts.append((sample_dir, "rollout_0", success))
        if limit and len(rollouts) >= limit:
            break
    return rollouts[:limit] if limit else rollouts


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run motivation experiment evaluation (3-stage)")
    parser.add_argument("--limit", type=int, default=10, help="Max number of rollouts to evaluate")
    parser.add_argument("--failed-only", action="store_true", help="Only evaluate failed rollouts")
    parser.add_argument("--sample-file", type=str, default=None, help="JSON file with [(sample_id, rollout, is_success), ...]")
    parser.add_argument("--base-dir", type=str, default=BASE_DIR, help="Base directory for trajectory data")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--clear-cache", action="store_true", help="Clear A1/A2 cache before running")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output file")
    args = parser.parse_args()

    if args.clear_cache and os.path.exists(CACHE_DIR):
        import shutil
        shutil.rmtree(CACHE_DIR)
        print("Cache cleared.")

    if args.sample_file:
        all_rollouts = [(sid, r, s) for sid, r, s in json.load(open(args.sample_file))]
    elif args.failed_only:
        all_rollouts = [(sid, r, False) for sid, r in find_failed_rollouts(args.base_dir, limit=args.limit)]
    else:
        all_rollouts = find_all_rollouts(args.base_dir, limit=args.limit)

    n_success = sum(1 for _, _, s in all_rollouts if s)
    n_failed = sum(1 for _, _, s in all_rollouts if not s)
    print(f"Evaluating {len(all_rollouts)} rollouts ({n_success} success, {n_failed} failed)\n")

    out_path = args.output or str(_THIS_DIR / "motivation_analysis_results.json")
    results = []
    completed = set()
    if args.resume and os.path.exists(out_path):
        results = json.load(open(out_path))
        completed = {(r["sample_id"], r["rollout"]) for r in results}
        print(f"Resuming from {out_path} with {len(results)} completed results.\n")

    for i, (sample_id, rollout, is_success) in enumerate(all_rollouts):
        if (sample_id, rollout) in completed:
            continue

        print(f"{'='*70}")
        print(f"[{i+1}/{len(all_rollouts)}] {sample_id}/{rollout} ({'success' if is_success else 'FAILED'})")
        print(f"{'='*70}")

        result = run_pipeline(sample_id, rollout, args.base_dir, is_success=is_success)
        results.append(result)
        completed.add((sample_id, rollout))

        with open(out_path, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        m = result.get("cue_metrics", {})
        cu = f"{m.get('cue_utilization', 0):.2f}" if m.get('cue_utilization') is not None else '?'
        try:
            c_json = parse_json_output(result["stage_c"])
            suff = "Y" if c_json.get("cue_basis_sufficient_for_targeted_retrieval") else "N"
            omit = "Y" if c_json.get("material_cue_omission") else "N"
            fix = "Y" if c_json.get("fixated_on_single_cue") else "N"
        except:
            suff = omit = fix = "?"
        print(f"  >> CU={cu} CBS={suff} MCOR={omit} SCFR={fix}")
        print()

    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nFull results saved to {out_path}")

    # ==================== SUMMARY ====================
    success_results = [r for r in results if r.get("success")]
    failed_results = [r for r in results if not r.get("success")]

    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    for r in results:
        m = r.get("cue_metrics", {})
        label = "OK" if r.get("success") else "FAIL"
        cu = f"{m.get('cue_utilization', 0):.2f}" if m.get('cue_utilization') is not None else '?'
        eu = f"{m.get('effective_cue_utilization', 0):.2f}" if m.get('effective_cue_utilization') is not None else '?'
        try:
            c_json = parse_json_output(r["stage_c"])
            suff = "Y" if c_json.get("cue_basis_sufficient_for_targeted_retrieval") else "N"
            omit = "Y" if c_json.get("material_cue_omission") else "N"
            fix = "Y" if c_json.get("fixated_on_single_cue") else "N"
        except:
            suff = omit = fix = "?"
        print(f"  {r['sample_id']:10s}/{r['rollout']:9s} [{label:4s}] CU={cu} EU={eu} CBS={suff} MCOR={omit} SCFR={fix}")

    # ==================== COMPARATIVE STATS ====================
    def _aggregate_group(group: List[Dict], group_name: str):
        if not group:
            return
        cue_utils = [r["cue_metrics"]["cue_utilization"] for r in group if r.get("cue_metrics", {}).get("cue_utilization") is not None]
        eff_utils = [r["cue_metrics"]["effective_cue_utilization"] for r in group if r.get("cue_metrics", {}).get("effective_cue_utilization") is not None]
        n_suff = 0
        n_omit = 0
        n_misuse_rollout = 0
        n_fixated = 0
        for r in group:
            try:
                c_json = parse_json_output(r["stage_c"])
                if c_json.get("cue_basis_sufficient_for_targeted_retrieval"):
                    n_suff += 1
                if c_json.get("material_cue_omission"):
                    n_omit += 1
                if c_json.get("fixated_on_single_cue"):
                    n_fixated += 1
                if any(u.get("status") == "used_inappropriately" for u in c_json.get("cue_usage", [])):
                    n_misuse_rollout += 1
            except:
                pass
        n = len(group)
        print(f"  {group_name} (n={n}):")
        if cue_utils:
            print(f"    Macro CueUtil:          {sum(cue_utils)/len(cue_utils):.3f}")
        if eff_utils:
            print(f"    Macro EffectiveCueUtil: {sum(eff_utils)/len(eff_utils):.3f}")
        print(f"    CBS (sufficient basis): {n_suff}/{n} ({100*n_suff/n:.0f}%)")
        print(f"    MCOR (material omit):   {n_omit}/{n} ({100*n_omit/n:.0f}%)")
        print(f"    CMI (any misuse):       {n_misuse_rollout}/{n} ({100*n_misuse_rollout/n:.0f}%)")
        print(f"    SCFR (fixation):        {n_fixated}/{n} ({100*n_fixated/n:.0f}%)")

    print(f"\n{'='*70}")
    print("COMPARATIVE STATISTICS")
    print(f"{'='*70}")
    _aggregate_group(success_results, "Success")
    _aggregate_group(failed_results, "Failed")



if __name__ == "__main__":
    main()