"""Stage 1 v2: parse SFT-36K plan-mode trajectories into records.jsonl.

Difference from v1:
- Per-domain cap 500 at Stage 1 (v1 kept all 36k and capped in Stage 2).
- Each record now carries the intermediate trajectory (execution_trace),
  the final answer + reasoning, and plan-vs-execution deviation, not just
  the turn-0 <plan> block.

Trajectory shape (all 7 domains, verified):
  turn 0: from=human       (the question, prefixed with <image>)
  turn 1: from=gpt         (<plan>...</plan> only)
  turn 2k (k>=1): from=gpt (<think>...</think> + <tool_call>{...}</tool_call>)
  turn 2k+1: from=observation  (<observation>...tool result...</observation>)
  final gpt turn: <think>...</think> + <response>...\boxed{ANSWER}...</response>

We do NOT truncate on record count during the read; we shuffle within each
domain then take the first `per_domain_cap` (default 500). Seed fixed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

SFT_ROOT = Path(os.environ.get("SFT_ROOT", Path(__file__).parent / "data" / "Search-VL-SFT-36K"))
DOMAINS = ["fvqa", "livevqa", "palace", "webqa", "wiki_art", "wiki_en", "wiki_zh"]

OUT_DIR = Path(__file__).parent / "stage1_outputs"
OUT_PATH = OUT_DIR / "records.jsonl"

# --------- regex ---------

PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)
OBS_RE = re.compile(r"<observation>(.*?)</observation>", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")

SECTIONS = {
    "qdec": ("Question Decomposition", "Visual First-Pass"),
    "vfp": ("Visual First-Pass", "Knowledge Gap"),
    "kgap": ("Knowledge Gap", "Tool-Chain Strategy"),
    "tcs": ("Tool-Chain Strategy", "Stop Criterion"),
    "stop": ("Stop Criterion", None),
}

# --------- helpers ---------

def extract_section(plan_text: str, start_hdr: str, end_hdr: str | None) -> str:
    """Slice a section out of the plan block by its bolded header."""
    start_pat = re.compile(rf"\*\*\d+\.\s*{re.escape(start_hdr)}\*\*")
    m = start_pat.search(plan_text)
    if not m:
        return ""
    start = m.end()
    if end_hdr:
        end_pat = re.compile(rf"\*\*\d+\.\s*{re.escape(end_hdr)}\*\*")
        m2 = end_pat.search(plan_text, start)
        end = m2.start() if m2 else len(plan_text)
    else:
        end = len(plan_text)
    return plan_text[start:end].strip()


def summarize_args(name: str, args: dict[str, Any], max_chars: int = 200) -> str:
    """Compact tool_call arguments to a human-readable one-liner.

    Keep the signal we actually care about downstream:
      - image_search / layout_parsing / sharpen / super_resolution: image ref + numeric knob
      - text_search / web_search: query text (main T-mining signal) + top_k
      - crop: bbox coordinates (the pre-step signal for T-mining)
    Everything else is dropped.
    """
    if not isinstance(args, dict):
        return ""
    parts: list[str] = []
    if name in ("image_search", "layout_parsing", "sharpen", "super_resolution"):
        img = args.get("url") or args.get("image") or ""
        if img:
            parts.append(f"image={img}")
        if name == "sharpen" and "amount" in args:
            parts.append(f"amount={args['amount']}")
        if name == "super_resolution" and "scale" in args:
            parts.append(f"scale={args['scale']}")
    elif name in ("text_search", "web_search"):
        q = args.get("q") or ""
        parts.append(f'q="{q}"')
        if "top_k" in args:
            parts.append(f"top_k={args['top_k']}")
    elif name == "crop":
        img = args.get("image", "")
        x, y = args.get("x"), args.get("y")
        w, h = args.get("width"), args.get("height")
        if img:
            parts.append(f"image={img}")
        if None not in (x, y, w, h):
            parts.append(f"bbox=({x},{y},{w},{h})")
    else:
        for k, v in list(args.items())[:4]:
            parts.append(f"{k}={v}")
    s = "; ".join(parts)
    if len(s) > max_chars:
        s = s[: max_chars - 3] + "..."
    return s


def parse_tool_calls_full(gpt_value: str) -> list[dict[str, Any]]:
    """Return [{name, args_summary}] for every tool_call in a gpt turn (order preserved)."""
    out: list[dict[str, Any]] = []
    for m in TOOL_CALL_RE.finditer(gpt_value):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if not isinstance(name, str):
            continue
        out.append({
            "name": name,
            "args_summary": summarize_args(name, obj.get("arguments") or {}),
        })
    return out


def clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize_observation(obs_value: str, max_chars: int = 400) -> str:
    """Extract the readable head of an observation turn.

    Observations look like:
      <observation>Tool execution result:
      { "summary": "<think>...</think>\\n\\n<results>Passage 1: ...", ... }
      </observation>
    We strip the outer <observation>/JSON wrapper if we can, then clip.
    """
    m = OBS_RE.search(obs_value)
    inner = m.group(1) if m else obs_value
    inner = inner.strip()
    # try to peel off `Tool execution result:` header
    inner = re.sub(r"^Tool execution result:\s*", "", inner, flags=re.IGNORECASE)
    # try to lift the "summary" field out of a JSON blob
    if inner.startswith("{"):
        try:
            obj = json.loads(inner)
            summary = obj.get("summary") if isinstance(obj, dict) else None
            if isinstance(summary, str) and summary.strip():
                inner = summary
        except json.JSONDecodeError:
            pass
    # strip internal think tags in observation summary (they're the tool-side model's reasoning)
    inner = re.sub(r"<think>.*?</think>", "", inner, flags=re.DOTALL)
    inner = re.sub(r"\s+", " ", inner).strip()
    return clip(inner, max_chars)


def get_reasoning(gpt_value: str, max_chars: int = 400) -> str:
    m = THINK_RE.search(gpt_value)
    return clip(m.group(1), max_chars) if m else ""


def extract_final_answer(gpt_value: str, max_chars: int = 200) -> str:
    """Prefer \\boxed{X}; fallback to last non-empty line of <response>."""
    boxed = BOXED_RE.findall(gpt_value)
    if boxed:
        return clip(boxed[-1], max_chars)
    m = RESPONSE_RE.search(gpt_value)
    if m:
        body = m.group(1).strip()
        # remove any inner \boxed reference already handled above
        # otherwise last non-empty line is typically the answer
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if lines:
            return clip(lines[-1], max_chars)
    return ""


TCS_CHAIN_RE = re.compile(
    r"`?([a-z_]+)`?(?:\s*(?:->|→|›|»|—>|=>)\s*`?([a-z_]+)`?)+"
)

def parse_planned_chain(tcs_text: str) -> list[str]:
    """Parse the tool chain the plan intends to run.

    TCS reliably opens with an inline arrow-separated chain like
    `image_search -> text_search -> synthesize`. We look for that pattern
    first, and only fall back to a first-occurrence tool-name scan if no
    arrow chain is found. This avoids counting a tool name twice when it
    reappears in later prose as a fallback discussion.
    """
    tool_vocab = {"image_search", "text_search", "web_search",
                  "crop", "layout_parsing", "sharpen", "super_resolution"}
    lower = tcs_text.lower()
    # find the first arrow-separated chain in the section header
    m = TCS_CHAIN_RE.search(lower)
    if m:
        # re-scan the matched span to pull every token that arrows link
        span = m.group(0)
        toks = re.findall(r"[a-z_]+", span)
        chain = [t for t in toks if t in tool_vocab]
        if chain:
            return chain
    # fallback: first-occurrence scan, dedup adjacent
    firsts: list[tuple[int, str]] = []
    for t in tool_vocab:
        j = lower.find(t)
        if j >= 0:
            firsts.append((j, t))
    firsts.sort()
    seen: list[str] = []
    for _, t in firsts:
        if not seen or seen[-1] != t:
            seen.append(t)
    return seen


def classify_deviation(planned: list[str], actual: list[str]) -> str:
    if not planned:
        return "no_plan"
    if planned == actual:
        return "match"
    p_set, a_set = set(planned), set(actual)
    if a_set == p_set and actual != planned:
        return "reordered"
    if p_set.issubset(a_set) and len(actual) > len(planned):
        return "extra_step"
    if a_set.issubset(p_set) and len(actual) < len(planned):
        return "missing_step"
    return "divergent"


# --------- main record builder ---------

def parse_record(idx: int, domain: str, rec: dict[str, Any], image_root: Path
                 ) -> dict[str, Any] | None:
    convs = rec.get("conversations") or []
    if not convs:
        return None

    # question = first human turn (strip <image>)
    question = ""
    for c in convs:
        if c.get("from") == "human":
            question = re.sub(r"^<image>\s*", "", (c.get("value") or "").strip())
            break

    # plan block = first gpt turn's <plan>
    plan_text = ""
    for c in convs:
        if c.get("from") == "gpt":
            m = PLAN_RE.search(c.get("value") or "")
            plan_text = m.group(1) if m else ""
            break
    if not plan_text:
        return None
    sec = {k: extract_section(plan_text, s, e) for k, (s, e) in SECTIONS.items()}
    if not sec["vfp"] or not sec["kgap"]:
        return None

    # execution trace: enumerate gpt turns AFTER the plan turn, pair with next observation
    gpt_indices = [i for i, c in enumerate(convs) if c.get("from") == "gpt"]
    if len(gpt_indices) < 2:
        # trajectory only has plan turn — no execution
        exec_trace = []
        final_gpt_idx = gpt_indices[0] if gpt_indices else -1
    else:
        # gpt_indices[0] = plan turn; last one = final synthesis; middle ones = tool-issuing turns
        final_gpt_idx = gpt_indices[-1]
        exec_trace = []
        for turn_no, gi in enumerate(gpt_indices[1:-1], start=1):
            gpt_v = convs[gi].get("value") or ""
            # find the observation turn that follows
            obs_summary = ""
            for j in range(gi + 1, len(convs)):
                if convs[j].get("from") == "observation":
                    obs_summary = summarize_observation(convs[j].get("value") or "")
                    break
                if convs[j].get("from") == "gpt":
                    break  # no observation between two gpt turns
            exec_trace.append({
                "turn": turn_no,
                "reasoning": get_reasoning(gpt_v),
                "tool_calls": parse_tool_calls_full(gpt_v),
                "result_summary": obs_summary,
            })

    # final answer channel
    if final_gpt_idx >= 0:
        final_v = convs[final_gpt_idx].get("value") or ""
        final_reasoning = get_reasoning(final_v)
        final_answer = extract_final_answer(final_v)
    else:
        final_reasoning = ""
        final_answer = ""

    # tool_call_sequence (flat name list across all gpt turns) — preserved for T-mining
    tools: list[str] = []
    for gi in gpt_indices:
        for tc in parse_tool_calls_full(convs[gi].get("value") or ""):
            tools.append(tc["name"])

    # plan vs exec
    planned = parse_planned_chain(sec["tcs"])
    dev = classify_deviation(planned, tools)

    # image
    imgs = rec.get("images") or []
    if isinstance(imgs, list) and imgs:
        rel = imgs[0]
        image_path = str(image_root / rel) if not os.path.isabs(rel) else rel
    else:
        image_path = ""
    image_exists = bool(image_path) and Path(image_path).is_file()

    return {
        "record_id": f"{domain}#{idx}",
        "domain": domain,
        "question": clip(question, 400),
        "image_path": image_path,
        "image_exists": image_exists,
        # plan block (turn 0)
        "qdec": sec["qdec"],
        "vfp": sec["vfp"],
        "kgap": sec["kgap"],
        "tcs": sec["tcs"],
        "stop": sec["stop"],
        # trajectory-level counts
        "n_turns_gpt": len(gpt_indices),
        "tool_call_sequence": tools,
        # execution channel (mid-turn info)
        "execution_trace": exec_trace,
        # final answer channel
        "final_reasoning": final_reasoning,
        "final_answer": final_answer,
        # plan vs exec
        "plan_vs_exec": {
            "planned_chain": planned,
            "actual_chain": tools,
            "deviation": dev,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain-cap", type=int, default=500,
                    help="cap records taken per domain (fixed seed shuffle)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    out_rows: list[dict[str, Any]] = []
    per_domain_stats: list[tuple[str, int, int]] = []  # (domain, seen, kept)
    for domain in DOMAINS:
        path = SFT_ROOT / domain / f"{domain}_llama_factory_clean_plan_mode.json"
        # naming quirk: some domains use different file stems; scan for _plan_mode.json
        if not path.is_file():
            candidates = list((SFT_ROOT / domain).glob("*_plan_mode.json"))
            if not candidates:
                print(f"[stage1] SKIP {domain}: no *_plan_mode.json", flush=True)
                continue
            path = candidates[0]
        print(f"[stage1] loading {path}", flush=True)
        data = json.load(path.open())
        indices = list(range(len(data)))
        rng.shuffle(indices)
        image_root = SFT_ROOT / domain
        kept = 0
        seen = 0
        for orig_idx in indices:
            seen += 1
            rec = parse_record(orig_idx, domain, data[orig_idx], image_root)
            if rec is None:
                continue
            out_rows.append(rec)
            kept += 1
            if kept >= args.per_domain_cap:
                break
        per_domain_stats.append((domain, seen, kept))
        print(f"[stage1]   {domain}: seen={seen} kept={kept}", flush=True)

    with OUT_PATH.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # sanity stats
    dev_c = Counter(r["plan_vs_exec"]["deviation"] for r in out_rows)
    dom_c = Counter(r["domain"] for r in out_rows)
    exec_len_c = Counter(len(r["execution_trace"]) for r in out_rows)
    print()
    print(f"[stage1] wrote {len(out_rows)} records -> {OUT_PATH}", flush=True)
    print(f"[stage1] per-domain kept: {dict(dom_c)}", flush=True)
    print(f"[stage1] plan_vs_exec deviation: {dict(dev_c)}", flush=True)
    print(f"[stage1] execution_trace length dist: {dict(sorted(exec_len_c.items()))}",
          flush=True)


if __name__ == "__main__":
    main()