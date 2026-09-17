"""Trajectory formatter for mining prompts.

Reads a v2rp mentor rollout dir and returns:
    - fmt_trajectory: compact turn-by-turn text (tool_name + params + result-snippet)
    - final_answer: extracted <answer>...</answer> from last turn's text_output
    - verdict: "correct" | "incorrect" | "unknown" from metrics.json accuracy_score
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _snippet(text: str, cap: int = 500) -> str:
    text = (text or "").strip()
    if len(text) <= cap:
        return text
    return text[:cap].rstrip() + " …[truncated]"


def _fmt_tool_call(tool_call: Dict[str, Any]) -> str:
    name = tool_call.get("tool_name", "?")
    params = tool_call.get("parameters", {})
    result = tool_call.get("result", "")
    keep_params = {k: v for k, v in params.items() if k not in ("image_url",)}
    if "image_url" in params:
        keep_params["image_url"] = "<image>"
    return (
        f"  → tool_name={name} params={json.dumps(keep_params, ensure_ascii=False)}\n"
        f"  ← result: {_snippet(str(result), cap=600)}"
    )


def format_rollout(traj_path: str) -> Tuple[str, str]:
    """Return (formatted_trace_text, final_answer)."""
    if not os.path.exists(traj_path):
        return "(missing trajectory)", ""
    lines: List[Dict[str, Any]] = []
    with open(traj_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                lines.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    if not lines:
        return "(empty trajectory)", ""

    parts: List[str] = []
    final_answer = ""
    for entry in lines[1:]:  # skip header
        turn = entry.get("turn_idx", "?")
        if "tool_call" in entry:
            parts.append(f"[turn {turn}]\n{_fmt_tool_call(entry['tool_call'])}")
        elif "text_output" in entry:
            txt = (entry.get("text_output") or "").strip()
            m = _ANSWER_RE.search(txt)
            if m:
                final_answer = m.group(1).strip()
                parts.append(f"[turn {turn}] FINAL: {_snippet(txt, cap=800)}")
            else:
                parts.append(f"[turn {turn}] {_snippet(txt, cap=300)}")
    return "\n\n".join(parts), final_answer


def read_verdict(rollout_dir: str) -> str:
    path = os.path.join(rollout_dir, "metrics.json")
    if not os.path.exists(path):
        return "unknown"
    try:
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
        score = m.get("accuracy_score")
        if score == 1.0:
            return "correct"
        if score == 0.0:
            return "incorrect"
        return f"score={score}"
    except Exception:
        return "unknown"


def load_case_metadata(sample_dir: str) -> Dict[str, Any]:
    """Collect question / gt / rollouts / mentor JSON for one sample dir."""
    out: Dict[str, Any] = {
        "sample_dir": sample_dir,
        "doc_id": os.path.basename(sample_dir),
        "question": "",
        "ground_truth": "",
        "rollouts": [],
        "mentor": None,
    }
    mentor_path = os.path.join(sample_dir, "mentor.json")
    if os.path.exists(mentor_path):
        with open(mentor_path, "r", encoding="utf-8") as f:
            out["mentor"] = json.load(f)

    rollout_dirs = sorted(
        d for d in os.listdir(sample_dir)
        if d.startswith("rollout_") and os.path.isdir(os.path.join(sample_dir, d))
    )
    for rd in rollout_dirs:
        rdir = os.path.join(sample_dir, rd)
        traj_path = os.path.join(rdir, "traj.jsonl")
        formatted, final = format_rollout(traj_path)
        verdict = read_verdict(rdir)
        with open(traj_path, "r", encoding="utf-8") as f:
            first = f.readline().strip()
        header = json.loads(first) if first else {}
        if not out["question"]:
            init_p = header.get("initial_prompt", "")
            out["question"] = init_p.replace("<image>", "").strip()
        if not out["ground_truth"]:
            out["ground_truth"] = header.get("ground_truth", "")
        out["rollouts"].append({
            "name": rd,
            "formatted": formatted,
            "final_answer": final,
            "verdict": verdict,
        })
    return out


def find_case_images(sample: Dict[str, Any], image_folder: str) -> List[str]:
    """Return absolute image paths for a sample (from benchmark JSON, list under 'images')."""
    return [os.path.join(image_folder, name) for name in sample.get("images", [])]
