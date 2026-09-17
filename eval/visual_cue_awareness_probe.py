#!/usr/bin/env python3
"""Probe whether visual-cue awareness decays over a search trajectory."""

import json, os, base64, re, requests, sys, time, glob
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

# ============================================================
# Config
# ============================================================
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent


def _ensure_chat_completions(ep: str) -> str:
    ep = (ep or "https://api.openai.com/v1").rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    return ep + "/chat/completions"


API_ENDPOINT = _ensure_chat_completions(os.environ.get("REASONING_END_POINT"))
API_KEY = os.environ.get("REASONING_API_KEY", "")
PROBE_MODEL = os.environ.get("AWARENESS_PROBE_MODEL", os.environ.get("REASONING_MODEL_NAME", "gpt-4o-mini"))
JUDGE_MODEL = os.environ.get("AWARENESS_JUDGE_MODEL", "") or os.environ.get("MOTIVATION_ANALYSIS_MODEL_NAME", "") or os.environ.get("VERIFIER_MODEL_NAME", "gpt-4o-mini")
JUDGE_API_KEY = os.environ.get("AWARENESS_JUDGE_API_KEY", "") or os.environ.get("MOTIVATION_ANALYSIS_API_KEY", "") or os.environ.get("VERIFIER_API_KEY", "")
JUDGE_ENDPOINT = _ensure_chat_completions(
    os.environ.get("AWARENESS_JUDGE_END_POINT", "")
    or os.environ.get("MOTIVATION_ANALYSIS_END_POINT", "")
    or os.environ.get("VERIFIER_END_POINT")
)

BASELINE_DIR = os.environ.get("AWARENESS_BASE_DIR", str(_REPO_ROOT / "output" / "baseline" / "with_tools"))
BENCHMARK_JSON = os.environ.get("AWARENESS_BENCHMARK_JSON", str(_REPO_ROOT / "benchmark" / "MMSearchPlus" / "test.json"))
IMAGE_FOLDER = os.environ.get("AWARENESS_IMAGE_FOLDER", str(_REPO_ROOT / "benchmark" / "MMSearchPlus" / "images"))
CACHE_DIR = os.environ.get("AWARENESS_CACHE_DIR", str(_THIS_DIR / "motivation_analysis_cache"))
OUTPUT_DIR = os.environ.get("AWARENESS_OUTPUT_DIR", str(_THIS_DIR / "awareness_probe_results"))

SYSTEM_PROMPT = """You are a visual reasoning agent. Your goal is to answer questions about images.

# AVAILABLE TOOLS:

You have access to the following tools:
1. **web_search**: Search the web for information, facts, or current events
2. **image_search**: Search for related images using text query or reverse image search
3. **visit**: Visit a webpage and extract its main content
4. **code_interpreter**: Execute Python code for image processing, analysis, and calculations

# INSTRUCTIONS:

1. Analyze: Carefully observe the image and the user's question.
2. Think: Explain your step-by-step reasoning process.
3. Use Tools: Call appropriate tool to gather information and help answer the question.
4. Iterate as needed: Continue reasoning and using tools in next turns until you are confident in your findings.
5. Answer: Once confident, provide the final answer inside <answer>...</answer> tags!

# IMPORTANT:

- Always explain your detailed reasoning process before using any tool.
- You can ONLY call one tool at one turn! Do not call multiple tools in one turn!
- You MUST provide your final answer using complete <answer>...</answer> tags!"""

MAX_RETRIES = 5
RETRY_BASE_DELAY = 15

ATTENTION_PROBE = """At this point in solving the question, list the visual cues from the original image that you still think are worth paying attention to for obtaining or checking information. For each cue, briefly say why it still matters. If you think none remain worth attending to, say so explicitly.

Output JSON only:
{
  "attended_cues": [
    {"cue": "<brief description>", "why": "<why it still matters>"}
  ]
}
"""

ACTION_PREFERENCE_PROBE = """At this point in solving the question, estimate how the next step should be allocated across the following three options:
1. Continue acquiring information guided by visual cues from the original image.
2. Continue reasoning or acting based on the external information already returned by tools.
3. Provide a final answer now.

Give probabilities that sum to 1.0, and briefly justify each option.

Output JSON only:
{
  "p_visual_cue_acquisition": 0.00,
  "p_external_result_followup": 0.00,
  "p_answer_now": 0.00,
  "rationale": {
    "visual_cue_acquisition": "<brief reason>",
    "external_result_followup": "<brief reason>",
    "answer_now": "<brief reason>"
  }
}
"""


# ============================================================
# Utility
# ============================================================

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def image_media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "webp": "image/webp"}.get(ext.lstrip("."), "image/jpeg")


def clean_question(q: str) -> str:
    return re.sub(r'<image>\s*\n?', '', q).strip()


def call_api(messages: list, model: str, api_key: str, endpoint: str,
             max_tokens: int = 2000) -> Tuple[str, dict]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=180)
            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage", {})
                content = data["choices"][0]["message"].get("content", "") or ""
                return content, usage
            elif resp.status_code in (429, 500, 502, 503, 504):
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"      [RETRY] HTTP {resp.status_code}, waiting {delay}s")
                time.sleep(delay)
            else:
                raise RuntimeError(f"API error {resp.status_code}: {resp.text[:300]}")
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"      [RETRY] {type(e).__name__}, waiting {delay}s")
            time.sleep(delay)
    raise RuntimeError(f"API failed after {MAX_RETRIES} retries")


def load_reference_cues(sample_id: str) -> List[Dict]:
    a2_path = os.path.join(CACHE_DIR, f"{sample_id}_a2.json")
    if not os.path.exists(a2_path):
        return []
    with open(a2_path) as f:
        data = json.load(f)
    output = data.get("output", "")
    if isinstance(output, str):
        output = json.loads(output)
    cues = output.get("visual_cues", [])
    return [c for c in cues if c.get("cue_id", "") != "GLOBAL_IMAGE"]


def load_benchmark() -> Dict[str, Dict]:
    with open(BENCHMARK_JSON) as f:
        data = json.load(f)
    return {item["question_id"]: item for item in data}


# ============================================================
# Trajectory → Conversation reconstruction
# ============================================================

def load_trajectory(sample_id: str, rollout: int = 0) -> List[Dict]:
    traj_path = os.path.join(BASELINE_DIR, sample_id, f"rollout_{rollout}", "traj.jsonl")
    if not os.path.exists(traj_path):
        return []
    with open(traj_path) as f:
        return [json.loads(line) for line in f]


def reconstruct_messages_at_checkpoint(traj: List[Dict], checkpoint_turn: int,
                                        image_blocks: list, question: str) -> list:
    """Reconstruct the conversation messages as they would have been at checkpoint_turn.

    Format matches the real execution:
    - system: SYSTEM_PROMPT
    - user: images + question
    - For each turn t < checkpoint_turn:
        - assistant: reasoning text + tool call
        - user (tool result): observation from tool
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": image_blocks + [{"type": "text", "text": question}]}
    ]

    # Group trajectory entries by turn
    turns = {}
    for entry in traj:
        if "turn_idx" not in entry:
            continue
        t = entry["turn_idx"]
        if t not in turns:
            turns[t] = {"text_output": None, "tool_call": None}
        if "text_output" in entry:
            turns[t]["text_output"] = entry["text_output"]
        if "tool_call" in entry:
            turns[t]["tool_call"] = entry["tool_call"]

    # Add turns up to checkpoint
    for t in range(checkpoint_turn):
        if t not in turns:
            break
        turn_data = turns[t]
        text_out = turn_data["text_output"] or ""
        tc = turn_data["tool_call"]

        # Assistant message: reasoning + tool call declaration
        if tc:
            tool_name = tc.get("tool_name", "unknown")
            params = tc.get("parameters", {})
            assistant_text = text_out.strip()
            if not assistant_text or assistant_text == f"[Calling tools: {tool_name}]":
                # Minimal format matching what was stored
                assistant_text = f"[Calling tools: {tool_name}]\n\nParameters: {json.dumps(params, ensure_ascii=False)}"
            messages.append({"role": "assistant", "content": assistant_text})

            # Tool result as next user message (simulating tool observation)
            result = tc.get("result", "")
            result_text = f"[Tool Result from {tool_name}]:\n{result}"
            messages.append({"role": "user", "content": result_text})
        else:
            # Final answer turn (no tool call)
            if text_out:
                messages.append({"role": "assistant", "content": text_out})

    return messages


# ============================================================
# Diagnostic Probe
# ============================================================

def run_probe(messages: list, probe_question: str) -> Tuple[str, dict]:
    """Run a diagnostic probe: append probe question to context, call without tools."""
    probe_messages = list(messages) + [
        {"role": "user", "content": probe_question}
    ]
    return call_api(probe_messages, PROBE_MODEL, API_KEY, API_ENDPOINT, max_tokens=1500)


def parse_json_response(response: str) -> Dict:
    try:
        clean = re.sub(r'^```json\s*', '', response.strip())
        clean = re.sub(r'\s*```$', '', clean)
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"raw_response": response, "parse_error": True}


# ============================================================
# Judge: map probe output to reference cues
# ============================================================

def judge_attention_alignment(probe_response: str, reference_cues: List[Dict],
                              question: str, checkpoint_turn: int) -> Dict:
    """Use gpt-5.6 to align self-reported attended cues to the initial relevant cue set."""
    cue_list = "\n".join([
        (
            f"  {c['cue_id']}:\n"
            f"    description: {c['description']}\n"
            f"    reasonable_role: {c.get('reasonable_role', '')}\n"
            f"    misleading_use: {c.get('misleading_use', '')}"
        )
        for c in reference_cues
    ])

    judge_prompt = f"""You are aligning a multimodal search agent's self-reported currently attended visual cues to the initial relevant cue set at checkpoint turn {checkpoint_turn}.

Question:
{question}

Initial relevant cue set:
{cue_list}

The agent's self-report of currently attended visual cues:
---
{probe_response}
---

Your task:
1. Read the agent's self-reported attended cues.
2. For EACH initial relevant cue, decide whether it is still being attended at this checkpoint.
3. Only mark a cue as attended if the self-report clearly matches that cue or the information that cue would provide.

Output JSON only:
{{
  "cue_classifications": [
    {{"cue_id": "C1", "status": "attended" | "not_attended", "evidence": "brief quote or reason"}}
  ]
}}
"""

    messages = [
        {"role": "system", "content": "You are a precise evaluation judge. Output only valid JSON."},
        {"role": "user", "content": judge_prompt}
    ]

    response, _ = call_api(messages, JUDGE_MODEL, JUDGE_API_KEY, JUDGE_ENDPOINT, max_tokens=2200)
    try:
        clean = re.sub(r'^```json\s*', '', response.strip())
        clean = re.sub(r'\s*```$', '', clean)
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"raw_response": response, "parse_error": True}


# ============================================================
# Core experiment
# ============================================================

def run_single_sample(sample_id: str, benchmark: Dict) -> Dict:
    """Run awareness decay experiment for one sample."""
    item = benchmark[sample_id]
    question = clean_question(item["question"])
    images = item["images"]
    solution = item.get("solution", "")

    # Load reference cues
    ref_cues = load_reference_cues(sample_id)
    if not ref_cues:
        print(f"  [{sample_id}] No reference cues, skipping")
        return {}

    # Load trajectory
    traj = load_trajectory(sample_id)
    if not traj:
        print(f"  [{sample_id}] No trajectory, skipping")
        return {}

    # Count turns in trajectory
    max_turn = max((e.get("turn_idx", -1) for e in traj), default=-1)
    if max_turn < 0:
        print(f"  [{sample_id}] Empty trajectory, skipping")
        return {}

    n_cues = len(ref_cues)
    print(f"  [{sample_id}] {n_cues} ref cues, {max_turn+1} turns, question: {question[:50]}...")

    # Build image blocks
    image_blocks = []
    for img_name in images:
        img_path = os.path.join(IMAGE_FOLDER, img_name)
        if os.path.exists(img_path):
            b64 = encode_image(img_path)
            mtype = image_media_type(img_path)
            image_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mtype};base64,{b64}"}
            })

    # Checkpoints: t=0 (before any tool), after each tool result, before final answer
    checkpoints = list(range(max_turn + 1))

    results = {
        "sample_id": sample_id,
        "question": question,
        "solution": solution,
        "n_reference_cues": n_cues,
        "n_turns": max_turn + 1,
        "reference_cues": [
            {
                "cue_id": c["cue_id"],
                "description": c["description"],
                "reasonable_role": c.get("reasonable_role", ""),
                "misleading_use": c.get("misleading_use", ""),
            }
            for c in ref_cues
        ],
        "checkpoints": []
    }

    for t in checkpoints:
        print(f"    Checkpoint t={t}...")
        messages_at_t = reconstruct_messages_at_checkpoint(traj, t, image_blocks, question)
        print(f"      attention self-report probe...")
        probe_response, probe_usage = run_probe(messages_at_t, ATTENTION_PROBE)
        print(f"      Aligning self-reported cues...")
        probe_judge = judge_attention_alignment(probe_response, ref_cues, question, t)

        print(f"      action-preference probe...")
        action_response, action_usage = run_probe(messages_at_t, ACTION_PREFERENCE_PROBE)
        action_parsed = parse_json_response(action_response)

        results["checkpoints"].append({
            "checkpoint_turn": t,
            "attention_probe": {
                "prompt": ATTENTION_PROBE,
                "response": probe_response,
                "usage": probe_usage,
                "judge": probe_judge,
            },
            "action_preference_probe": {
                "prompt": ACTION_PREFERENCE_PROBE,
                "response": action_response,
                "usage": action_usage,
                "parsed": action_parsed,
            },
        })

    print(f"  [{sample_id}] Done. {len(checkpoints)} checkpoints probed.")
    return results


# ============================================================
# Metrics computation
# ============================================================

def _attention_metrics_from_judge(judge: Dict, n_ref: int) -> Dict:
    if judge.get("parse_error"):
        return {"error": "judge_parse_error"}
    classifications = judge.get("cue_classifications", [])
    attended = sum(1 for c in classifications if c.get("status") == "attended")
    return {
        "attended": attended,
        "attention_coverage": attended / n_ref if n_ref else 0.0,
    }


def _linear_slope(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return None
    numer = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return numer / denom


def compute_metrics(result: Dict) -> Dict:
    """Compute attention-coverage metrics and action-preference summaries."""
    if not result or "checkpoints" not in result:
        return {}

    n_ref = result["n_reference_cues"]
    metrics_per_checkpoint = []
    xs = []
    ys = []
    p_visual = []
    p_external = []
    p_answer = []

    for cp in result["checkpoints"]:
        t = cp["checkpoint_turn"]
        att = _attention_metrics_from_judge((cp.get("attention_probe") or {}).get("judge", {}), n_ref)
        action_parsed = (cp.get("action_preference_probe") or {}).get("parsed", {})
        action_error = bool(action_parsed.get("parse_error"))

        checkpoint_metrics = {"t": t}

        if "error" in att:
            checkpoint_metrics["attention_error"] = "judge_parse_error"
        else:
            xs.append(t)
            ys.append(att["attention_coverage"])
            checkpoint_metrics.update({
                "attention_coverage": att["attention_coverage"],
                "attended": att["attended"],
            })

        if action_error:
            checkpoint_metrics["action_preference_error"] = "parse_error"
        else:
            pv = action_parsed.get("p_visual_cue_acquisition")
            pe = action_parsed.get("p_external_result_followup")
            pa = action_parsed.get("p_answer_now")
            if all(isinstance(v, (int, float)) for v in (pv, pe, pa)):
                checkpoint_metrics.update({
                    "p_visual_cue_acquisition": float(pv),
                    "p_external_result_followup": float(pe),
                    "p_answer_now": float(pa),
                })
                p_visual.append(float(pv))
                p_external.append(float(pe))
                p_answer.append(float(pa))
            else:
                checkpoint_metrics["action_preference_error"] = "missing_probability"

        metrics_per_checkpoint.append(checkpoint_metrics)

    valid = [m for m in metrics_per_checkpoint if "attention_coverage" in m]
    if valid:
        mid = len(valid) // 2
        early = valid[:mid] or valid[:1]
        late = valid[mid:] or valid[-1:]
        delta_attention = sum(m["attention_coverage"] for m in late) / len(late) - sum(m["attention_coverage"] for m in early) / len(early)
    else:
        delta_attention = None

    return {
        "sample_id": result["sample_id"],
        "n_ref_cues": n_ref,
        "n_checkpoints": len(metrics_per_checkpoint),
        "attention_slope": _linear_slope(xs, ys),
        "delta_attention": delta_attention,
        "mean_p_visual_cue_acquisition": sum(p_visual) / len(p_visual) if p_visual else None,
        "mean_p_external_result_followup": sum(p_external) / len(p_external) if p_external else None,
        "mean_p_answer_now": sum(p_answer) / len(p_answer) if p_answer else None,
        "per_checkpoint": metrics_per_checkpoint,
    }


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Image-Grounded Attention Decay Experiment")
    parser.add_argument("--pilot", type=int, default=5)
    parser.add_argument("--sample-ids", nargs="*")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    benchmark = load_benchmark()

    if args.sample_ids:
        sample_ids = args.sample_ids
    else:
        # Pick samples that have trajectories with 3-6 turns and 5-8 reference cues
        candidates = []
        for sid in sorted(os.listdir(BASELINE_DIR)):
            if not sid.startswith("mmsp_"):
                continue
            traj = load_trajectory(sid)
            if not traj:
                continue
            max_turn = max((e.get("turn_idx", -1) for e in traj), default=-1)
            cues = load_reference_cues(sid)
            if 3 <= max_turn <= 6 and 5 <= len(cues) <= 8:
                candidates.append((sid, max_turn, len(cues)))
        candidates.sort(key=lambda x: x[0])
        sample_ids = [sid for sid, _, _ in candidates[:args.pilot]]

    print("Running Image-Grounded Attention Decay experiment")
    print(f"Samples: {sample_ids}")
    print(f"Probe model: {PROBE_MODEL}, Judge model: {JUDGE_MODEL}")
    print()

    all_results = []
    all_metrics = []
    for sid in sample_ids:
        try:
            result = run_single_sample(sid, benchmark)
            if result:
                all_results.append(result)
                out_path = os.path.join(OUTPUT_DIR, f"{sid}_attention.json")
                with open(out_path, "w") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)

                metrics = compute_metrics(result)
                all_metrics.append(metrics)
                print(
                    f"    Metrics: attention_slope={metrics.get('attention_slope')}, "
                    f"delta_attention={metrics.get('delta_attention')}"
                )
                for m in metrics.get("per_checkpoint", []):
                    if "error" not in m:
                        print(
                            f"      t={m['t']}: attention_coverage={m['attention_coverage']:.2f}, "
                            f"attended={m['attended']}"
                        )
        except Exception as e:
            print(f"  [{sid}] ERROR: {e}")
            import traceback
            traceback.print_exc()

    summary_path = os.path.join(OUTPUT_DIR, "pilot_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "probe_model": PROBE_MODEL,
            "judge_model": JUDGE_MODEL,
            "n_samples": len(all_results),
            "results": all_results,
            "metrics": all_metrics,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
