"""Stage 3 — VLM/LLM phrasing of nudge cards.

Reads:
  stage2_outputs/u_clusters_final.jsonl  (24 U candidates)
  stage2_outputs/t_candidates.jsonl       (16 T candidates)

For each U candidate: one VLM call with up to 5 exemplar (image + q + vfp + kgap)
plus aggregated KGAP-negative candidates and the Stage 2.5 title/trigger.
Output: {name, when, consider, avoid} soft-imperative card.

For each T candidate: one text-LLM call with the tool chain string plus 5
exemplar {question, vfp} pairs. Output: same card schema.

Writes:
  stage3_outputs/u_cards.jsonl
  stage3_outputs/t_cards.jsonl
  stage3_outputs/run.log
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
U_IN = ROOT / "stage2_outputs" / "u_clusters_final.jsonl"
T_IN = ROOT / "stage2_outputs" / "t_candidates.jsonl"
RECORDS_IN = ROOT / "stage1_outputs" / "records.jsonl"
OUT_DIR = ROOT / "stage3_outputs"
OUT_DIR.mkdir(exist_ok=True)
U_OUT = OUT_DIR / "domain_u_cards.jsonl"
T_OUT = OUT_DIR / "t_cards.jsonl"
LOG_FILE = OUT_DIR / "run.log"

BASE_URL = os.environ.get("REASONING_END_POINT") or "https://api.openai.com/v1"
MODEL = os.environ.get("REASONING_MODEL_NAME") or "gpt-4o-mini"
API_KEY = os.environ.get("REASONING_API_KEY") or os.environ.get("EXPERIENCE_API_KEY")

MAX_TOKENS = 4000
REQ_TIMEOUT = 240
MAX_RETRIES = 6

SOFT_LANGUAGE_RULE = (
    "Language rules for consider/avoid:\n"
    "- Use soft imperative phrasing (e.g., 'prefer', 'consider', 'when helpful', "
    "'it usually pays to', 'often better to').\n"
    "- Never use hard modals: no 'must', 'always', 'never', 'required', 'σ ≥ …', "
    "'you have to', 'do not <ever>'.\n"
    "- 'avoid' still uses soft phrasing — write it as 'try not to …' or 'it "
    "generally hurts to …', not as a prohibition.\n"
    "- One or two sentences per field. No filler like 'as an AI'."
)

U_SYSTEM_BASE = (
    "You are authoring one Visual-Cue Utilization pattern card for a "
    "multimodal search agent, distilled from a cluster of trajectories that "
    "share a similar (image, question) situation.\n\n"

    "The card should help the agent understand what visual information to "
    "carry forward from the image and why — which visible cues are relevant "
    "to the current question, what task role they play (identifying a subject, "
    "disambiguating an instance, supporting a judgment, providing a search "
    "anchor, or establishing evidence boundaries), and what conclusions they "
    "cannot support.\n\n"

    "You are given the Stage-2.5 cluster title and cue-utilization relation, "
    "up to five exemplar records (image + question + Visual First-Pass + "
    "Knowledge Gap), and recurring helpful or potentially misleading patterns "
    "observed across the cluster. Treat the Stage-2.5 title and relation as a "
    "cluster-boundary hint rather than a ground-truth lesson; check them "
    "against the exemplars and preserve the most specific reusable visual-cue "
    "utilization distinction they support.\n\n"

    "The resulting U card should describe what visual information to attend to "
    "and how it bears on the question, not prescribe how to call tools. It "
    "should remain meaningful if all tool names and tool sequences are removed. "
    "A useful card identifies which visible cues matter, clarifies the role "
    "they play in the task, and flags interpretations that the cues do not "
    "support — rather than merely saying to verify externally, search more, "
    "or avoid relying on memory.\n\n"

    "Visible or retrieved information may be useful as a breadcrumb or "
    "disambiguator without being sufficient as the final answer. Preserve the "
    "difference between direct answer evidence, useful search clues, and a "
    "genuinely unsupported claim.\n\n"
)

U_SYSTEM_TRACE_ADDENDUM = (
    "Each exemplar also includes a short execution trace. Use the trace only "
    "to determine how the agent's utilization of visual cues played out: which "
    "visible information was carried into queries or verification; whether that "
    "information was correctly interpreted; whether it was sufficient to narrow "
    "results; and whether unused cues could have disambiguated or corrected the "
    "search. Do NOT encode a tool sequence, an OCR-then-search recipe, or a "
    "query-rewriting rule in U — tool-call patterns belong in T. The trace is "
    "a source of cue-utilization CONSEQUENCES, not tool actions.\n\n"
)

U_SYSTEM_GROUNDING_ADDENDUM = (
    "The following visual-cue utilization concerns are useful analytical "
    "lenses when inspecting the cluster. They may overlap, and some clusters "
    "may not primarily instantiate any of them. Use them to INSPECT the "
    "cluster, not to force a label or determine the card in advance:\n"
    "  - referent:         wrong object/entity chosen as the cue to carry forward\n"
    "  - goal:             right object, wrong attribute or relation targeted\n"
    "  - carrier:          overlay / branding / UI text mistaken for scene-layer entity\n"
    "  - granularity:      right entity family, wrong instance (season / edition / year)\n"
    "  - cue_role:         visible information assigned the wrong task role (e.g. identifier treated as outcome evidence)\n"
    "  - instance_anchor:  cue too generic to pin a specific depicted instance\n"
    "  - evidence_need:    retrieved evidence is relevant but cue basis insufficient to verify\n"
    "  - misuse_risk:      a common misinterpretation of visible information in this situation\n"
    "If one or more concerns clearly apply, you may list them in the "
    "`analysis_tags` field (0..N tags allowed; empty list is fine). Do not "
    "add filler tags. Do not reshape the card text just to match a tag.\n\n"
    "Cue-utilization self-check (address these BEFORE writing the card, "
    "otherwise the card defaults to identity-first phrasing which is a known "
    "failure mode):\n"
    "  A. main entity vs relevant cue — the visually prominent thing is not "
    "always the cue that matters for the question. The relevant cue is whatever "
    "visible information bears on WHAT THE QUESTION ASKS (e.g. the venue behind "
    "a person, the object being held, the show a still is from). If the card "
    "assumes 'name the salient thing first', it over-commits to identity-first "
    "cue selection. Prefer language like 'identify which visible information "
    "the question actually needs before fixating on the most prominent element'.\n"
    "  B. carrier role is question-relative — overlays / captions / UI text / "
    "branding may be either the relevant cue (question asks about the show / "
    "channel / publisher) or a distractor (question asks about the scene "
    "behind the overlay). Do not blanket-suppress carrier layer; the card "
    "should reflect that a cue's task role is decided by the question.\n"
    "  C. cue role ≠ answer — visible information may identify participants, "
    "anchor an instance, provide disambiguation context, or serve as direct "
    "evidence. The card should clarify WHICH role the cue plays, so the agent "
    "does not treat an identifier as outcome evidence or a context marker as "
    "a direct answer.\n"
    "  D. identity is a means, not the goal — even when identity matters, the "
    "reason to pin it is to unlock the requested attribute. Cards that read "
    "'first name the thing, then answer' are too narrow; prefer 'keep the "
    "requested attribute in view while using identity cues, so that cue "
    "utilization effort matches what the question needs'.\n\n"
    "Structural self-check:\n"
    "  1. Does 'when' describe an image–question RELATION (what cues are "
    "present and what the question asks), not just a visual category?\n"
    "  2. Does 'consider' describe what visual information to carry forward "
    "and what role it plays, rather than prescribing a tool sequence?\n"
    "  3. Does 'avoid' name a specific misinterpretation or omission of "
    "visual cues, rather than a generic caution like 'verify externally'?\n"
    "  4. If you strip every tool name (image_search, text_search, crop, "
    "layout_parsing, etc.) from 'consider'/'avoid', does the card still make "
    "sense? If not, this belongs in T, not U — revise the phrasing to focus "
    "on cue utilization, not tool policy.\n\n"
)

U_SYSTEM_TAIL = (
    "Write a single soft-imperative nudge card as strict JSON:\n"
    '{"name": "<lower_snake_case, 3-6 words>", '
    '"when": "<one sentence stating the (image, question) situation — and optionally the turn-state — this nudge fires on>", '
    '"consider": "<one or two sentences of what to try; soft imperative>", '
    '"avoid": "<one or two sentences of what tends to fail; soft imperative>", '
    '"analysis_tags": ["<zero or more of: referent | goal | carrier | granularity | cue_role | instance_anchor | evidence_need | misuse_risk>"], '
    '"heterogeneous_note": "<optional: if the cluster mixes multiple triggers, note the umbrella here in one sentence; else empty string>"}\n\n'
    + SOFT_LANGUAGE_RULE +
    "\nWrite for the acting agent, not for a human reviewer. No prose outside JSON."
)


def _u_system(include_trace: bool) -> str:
    return (U_SYSTEM_BASE
            + (U_SYSTEM_TRACE_ADDENDUM if include_trace else "")
            + U_SYSTEM_GROUNDING_ADDENDUM
            + U_SYSTEM_TAIL)

T_SYSTEM_BASE = (
    "You are authoring one tool-use hint card for an image-search agent. You are "
    "given a tool-call chain string that appeared repeatedly across successful "
    "trajectories, along with 5 exemplar (question, agent's Visual First-Pass) "
    "pairs where that chain was used. Some tool names carry qualifiers:\n"
    "  - image_search[after_crop]: image_search invoked on a cropped region\n"
    "  - text_search[refined]: text_search where the query was tightened using "
    "prior turn's observations\n\n"
)

T_SYSTEM_TRACE_ADDENDUM = (
    "Each exemplar also carries a short execution trace (the agent's reasoning "
    "and the observation summary between tool calls). Use the traces to describe "
    "HOW to run this chain well — e.g. 'when the first image_search observation "
    "returns near-duplicates of the query image, feed the caption text into "
    "text_search rather than issuing another image_search' — rather than just "
    "restating the chain structure.\n\n"
)

T_SYSTEM_TAIL = (
    "Write a single soft-imperative hint card as strict JSON:\n"
    '{"name": "<lower_snake_case, 3-6 words>", '
    '"when": "<one sentence stating when this chain tends to be the right shape>", '
    '"consider": "<one or two sentences on how to execute the chain well; reference turn-level observations when a pattern is visible>", '
    '"avoid": "<one or two sentences on the failure mode this chain guards against>"}\n\n'
    + SOFT_LANGUAGE_RULE +
    "\nNo prose outside JSON."
)


def _t_system(include_trace: bool) -> str:
    return T_SYSTEM_BASE + (T_SYSTEM_TRACE_ADDENDUM if include_trace else "") + T_SYSTEM_TAIL


# ------------------------------ plumbing ------------------------------

_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with _log_lock:
        with LOG_FILE.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


_json_re = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str):
    if not text:
        return None, "empty"
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text), "ok"
    except Exception:
        m = _json_re.search(text)
        if m:
            try:
                return json.loads(m.group()), "ok_extracted"
            except Exception as e:
                return None, f"parse_fail:{e}"
        return None, "no_json"


def call_llm(system_prompt: str, user_content, model: str = MODEL):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": MAX_TOKENS,
    }
    body = json.dumps(payload).encode()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                BASE_URL + "/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as r:
                result = json.loads(r.read().decode())
                msg = (result.get("choices") or [{}])[0].get("message") or {}
                return msg.get("content") or "", result.get("usage") or {}, None
        except urllib.error.HTTPError as e:
            body_err = e.read().decode(errors="replace")[:400]
            if e.code in (408, 429, 500, 502, 503, 504):
                sleep = min(45, 2 ** attempt)
                log(f"  HTTP {e.code} retry {attempt}/{MAX_RETRIES}, sleep {sleep}s: {body_err[:120]}")
                time.sleep(sleep)
                continue
            return "", {}, f"HTTP {e.code}: {body_err}"
        except Exception as e:
            sleep = min(30, 2 ** attempt)
            log(f"  {type(e).__name__} retry {attempt}/{MAX_RETRIES}, sleep {sleep}s: {e}")
            time.sleep(sleep)
    return "", {}, "max_retries_exceeded"


def load_image_as_data_url(path: str) -> str:
    p = Path(path)
    ext = p.suffix.lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp"}.get(ext, "jpeg")
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:image/{mime};base64,{b64}"


HARD_MODAL_RE = re.compile(
    r"\b(must|always|never|required|shall|have to|has to|had to)\b|σ\s*[≥>=]", re.IGNORECASE
)


def audit_softness(card: dict) -> list[str]:
    hits = []
    for f in ("when", "consider", "avoid", "heterogeneous_note"):
        v = card.get(f) or ""
        for m in HARD_MODAL_RE.finditer(v):
            hits.append(f"{f}:{m.group()}")
    return hits


# ------------------------------ U phrasing ------------------------------

def format_trace_summary(trace: list, max_turns: int = 3,
                         max_reason: int = 180, max_obs: int = 200) -> str:
    """Compact per-turn digest for the phrasing prompts.

    Format:
      T1 tools=[image_search] think="..." obs="..."
      T2 tools=[text_search(refined)] think="..." obs="..."
      (+N more turns)
    """
    if not trace:
        return ""
    kept = trace[:max_turns]
    lines = []
    for t in kept:
        tools_seq = []
        for tc in t.get("tool_calls") or []:
            name = tc.get("name") or "?"
            args = (tc.get("args_summary") or "").strip()
            tools_seq.append(f"{name}({args})" if args else name)
        tools_str = ",".join(tools_seq) or "-"
        think = (t.get("reasoning") or "").strip().replace("\n", " ")[:max_reason]
        obs = (t.get("result_summary") or "").strip().replace("\n", " ")[:max_obs]
        lines.append(f"      T{t.get('turn','?')} tools=[{tools_str}] think=\"{think}\" obs=\"{obs}\"")
    if len(trace) > max_turns:
        lines.append(f"      (+{len(trace)-max_turns} more turns)")
    return "\n".join(lines)


def build_u_content(cluster: dict, max_exemplars: int = 5,
                    include_trace: bool = False):
    ex_records = cluster.get("exemplars", [])[:max_exemplars]
    text_parts = []
    text_parts.append(f"Cluster id: {cluster.get('cluster_id')}")
    text_parts.append(f"Cluster size: {cluster.get('size')} trajectories")
    text_parts.append(f"Domain distribution: {cluster.get('domain_distribution')}")
    text_parts.append(f"Stage-2.5 title: {cluster.get('vlm_title') or '(none)'}")
    text_parts.append(f"Stage-2.5 trigger summary: {cluster.get('vlm_trigger') or '(none)'}")
    origin = cluster.get("origin")
    if origin == "incoherent_parent_kept":
        text_parts.append(
            "\nNOTE: This cluster was flagged as heterogeneous by Stage 2.5 and "
            "sub-clustering did not cleanly separate it. Write the broadest useful "
            "nudge that still applies to most exemplars; if genuinely no single "
            "trigger covers them, set 'heterogeneous_note' to the umbrella pattern "
            "and keep 'consider'/'avoid' at that umbrella level."
        )
        subs = cluster.get("vlm_subgroups") or []
        if subs:
            text_parts.append("Stage-2.5 proposed subgroups (for context only):")
            for s in subs:
                text_parts.append(f"  - {s.get('title','')}: {s.get('trigger','')}")
    text_parts.append("\nExemplar trajectories (up to 5), image attached in order:")
    for i, ex in enumerate(ex_records):
        vfp = (ex.get("vfp") or "").strip().replace("\n", " ")[:500]
        kgap = (ex.get("kgap") or "").strip().replace("\n", " ")[:500]
        q = (ex.get("question") or "").strip().replace("\n", " ")
        text_parts.append(f"\n[{i}] domain={ex.get('domain')}")
        text_parts.append(f"    q: {q[:200]}")
        text_parts.append(f"    vfp: {vfp}")
        text_parts.append(f"    kgap: {kgap}")
        if include_trace:
            tsum = format_trace_summary(ex.get("execution_trace") or [])
            if tsum:
                text_parts.append("    trace:")
                text_parts.append(tsum)
            fa = (ex.get("final_answer") or "").strip().replace("\n", " ")[:120]
            if fa:
                text_parts.append(f"    final_answer: {fa}")
    avoids = cluster.get("avoid_candidates", [])[:6]
    if avoids:
        text_parts.append("\nRecurring helpful or potentially misleading patterns in this cluster (a source for both the positive 'consider' orientation and the 'avoid' boundary):")
        for a in avoids:
            a = a.strip().replace("\n", " ")[:260]
            text_parts.append(f"  - {a}")
    content = [{"type": "text", "text": "\n".join(text_parts)}]
    for ex in ex_records:
        p = ex.get("image_path")
        if p and Path(p).exists():
            try:
                content.append({"type": "image_url", "image_url": {"url": load_image_as_data_url(p)}})
            except Exception as e:
                log(f"  image_load_fail {p}: {e}")
    return content


def _retry_softness(system_prompt: str, user_content, prev_card: dict,
                    violations: list[str]) -> tuple[dict | None, str, dict]:
    """One-shot rewrite when the first draft used hard modals.

    Returns (card_or_None, status, usage). Called only when the first draft
    already parsed OK but tripped HARD_MODAL_RE.
    """
    hit_tokens = sorted({v.split(":", 1)[-1] for v in violations})
    reminder = (
        f"\n\nThe previous draft used hard modal tokens: {hit_tokens}. "
        "Rewrite with soft imperatives only (prefer / consider / when helpful / "
        "it usually pays to / often better to). No must / always / never / "
        "required / shall / σ ≥."
    )
    if isinstance(user_content, list):
        # Copy so we don't mutate the caller's content.
        user_content = list(user_content)
        if user_content and user_content[0].get("type") == "text":
            first = dict(user_content[0])
            first["text"] = first["text"] + reminder
            user_content[0] = first
        else:
            user_content.insert(0, {"type": "text", "text": reminder.strip()})
    else:
        user_content = str(user_content) + reminder
    content, usage, err = call_llm(system_prompt, user_content)
    if err:
        return None, f"retry_err:{err}", usage
    parsed, status = parse_json(content)
    return (parsed if isinstance(parsed, dict) else None), status, usage


def phrase_u_one(cluster: dict, include_trace: bool = False,
                 retry_on_hard_modal: bool = True) -> dict:
    cid = cluster.get("cluster_id")
    system_prompt = _u_system(include_trace)
    user_content = build_u_content(cluster, include_trace=include_trace)
    content, usage, err = call_llm(system_prompt, user_content)
    if err:
        return {
            "cluster_id": cid,
            "size": cluster.get("size"),
            "origin": cluster.get("origin"),
            "error": err,
            "card": None,
            "raw": content,
        }
    parsed, status = parse_json(content)
    card = parsed if isinstance(parsed, dict) else None
    softness_violations = audit_softness(card) if card else []
    retried = False
    if card and softness_violations and retry_on_hard_modal:
        log(f"  [retry U {cid}] hard_modal={softness_violations}, rewriting once")
        new_card, new_status, new_usage = _retry_softness(
            system_prompt, user_content, card, softness_violations)
        if new_card:
            card = new_card
            status = f"retry:{new_status}"
            softness_violations = audit_softness(card)
            usage = {"pass1": usage, "retry": new_usage}
        retried = True
    return {
        "cluster_id": cid,
        "size": cluster.get("size"),
        "origin": cluster.get("origin"),
        "domain_distribution": cluster.get("domain_distribution"),
        "vlm_title": cluster.get("vlm_title"),
        "card": card,
        "parse_status": status,
        "softness_violations": softness_violations,
        "retried_softness": retried,
        "usage": usage,
        "raw": None if card else content[:1500],
        "evidence_record_ids": [ex.get("record_id") for ex in cluster.get("exemplars", [])[:5]],
    }


# ------------------------------ T phrasing ------------------------------

def build_t_content(t_cand: dict, records_by_id: dict, max_exemplars: int = 5,
                    include_trace: bool = False):
    text_parts = []
    text_parts.append(f"Chain kind: {t_cand.get('kind')}")
    text_parts.append(f"Chain: {t_cand.get('chain')}")
    text_parts.append(f"Occurrences: {t_cand.get('w')} out of ~3500 trajectories (share {t_cand.get('share')})")
    text_parts.append(f"Domain distribution: {t_cand.get('domain_distribution')}")
    # Grab a few exemplar records that used this exact chain.
    ex_ids = t_cand.get("example_record_ids") or t_cand.get("example_records") or []
    if isinstance(ex_ids, list) and ex_ids and isinstance(ex_ids[0], dict):
        ex_ids = [e.get("record_id") for e in ex_ids]
    exs = [records_by_id[i] for i in ex_ids if i in records_by_id][:max_exemplars]
    if exs:
        text_parts.append("\nExemplar (question, VFP) pairs where this chain was used:")
        for i, r in enumerate(exs):
            q = (r.get("question") or "").strip().replace("\n", " ")[:200]
            vfp = (r.get("vfp") or "").strip().replace("\n", " ")[:400]
            text_parts.append(f"[{i}] domain={r.get('domain')} q: {q}")
            text_parts.append(f"    vfp: {vfp}")
            if include_trace:
                tsum = format_trace_summary(r.get("execution_trace") or [])
                if tsum:
                    text_parts.append("    trace:")
                    text_parts.append(tsum)
                fa = (r.get("final_answer") or "").strip().replace("\n", " ")[:120]
                if fa:
                    text_parts.append(f"    final_answer: {fa}")
    return "\n".join(text_parts)


def phrase_t_one(t_cand: dict, records_by_id: dict, include_trace: bool = False,
                 retry_on_hard_modal: bool = True) -> dict:
    system_prompt = _t_system(include_trace)
    user_content = build_t_content(t_cand, records_by_id, include_trace=include_trace)
    content, usage, err = call_llm(system_prompt, user_content)
    if err:
        return {
            "kind": t_cand.get("kind"),
            "chain": t_cand.get("chain"),
            "w": t_cand.get("w"),
            "error": err,
            "card": None,
            "raw": content,
        }
    parsed, status = parse_json(content)
    card = parsed if isinstance(parsed, dict) else None
    softness_violations = audit_softness(card) if card else []
    retried = False
    if card and softness_violations and retry_on_hard_modal:
        log(f"  [retry T {t_cand.get('kind')}] hard_modal={softness_violations}, rewriting once")
        new_card, new_status, new_usage = _retry_softness(
            system_prompt, user_content, card, softness_violations)
        if new_card:
            card = new_card
            status = f"retry:{new_status}"
            softness_violations = audit_softness(card)
            usage = {"pass1": usage, "retry": new_usage}
        retried = True
    return {
        "kind": t_cand.get("kind"),
        "chain": t_cand.get("chain"),
        "w": t_cand.get("w"),
        "share": t_cand.get("share"),
        "domain_distribution": t_cand.get("domain_distribution"),
        "card": card,
        "parse_status": status,
        "softness_violations": softness_violations,
        "retried_softness": retried,
        "usage": usage,
        "raw": None if card else content[:1500],
    }


# ------------------------------ main ------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-in", default=str(U_IN))
    ap.add_argument("--t-in", default=str(T_IN))
    ap.add_argument("--u-out", default=str(U_OUT))
    ap.add_argument("--t-out", default=str(T_OUT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-u", action="store_true")
    ap.add_argument("--skip-t", action="store_true")
    ap.add_argument("--include-trace", action="store_true",
                    help="Feed per-exemplar execution_trace summaries into the phrasing prompts (v1t variant).")
    ap.add_argument("--only-cluster", default=None,
                    help="Debug: process only this cluster_id (as string), print to stdout")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not API_KEY:
        print("[stage3] missing REASONING_API_KEY / EXPERIENCE_API_KEY", file=sys.stderr)
        return 2

    LOG_FILE.write_text("")
    log(f"[stage3] model={MODEL} workers={args.workers} include_trace={args.include_trace}")

    # -------------------- U --------------------
    if not args.skip_u:
        with open(args.u_in) as f:
            u_cands = [json.loads(l) for l in f if l.strip()]
        if args.only_cluster is not None:
            u_cands = [c for c in u_cands if str(c["cluster_id"]) == args.only_cluster]
        if args.limit:
            u_cands = u_cands[: args.limit]
        log(f"[stage3-U] phrasing {len(u_cands)} U candidates")
        u_results = [None] * len(u_cands)

        def _u(i_c):
            i, c = i_c
            u_results[i] = phrase_u_one(c, include_trace=args.include_trace)
            r = u_results[i]
            card = r.get("card") or {}
            log(
                f"  [U {r.get('cluster_id'):>6}] size={r.get('size'):>4} "
                f"origin={r.get('origin')[:20]:<20} name={card.get('name','?')!r} "
                f"soft_viol={len(r.get('softness_violations') or [])} err={r.get('error') is not None}"
            )

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(_u, list(enumerate(u_cands))))
        with open(args.u_out, "w") as f:
            for r in u_results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ok = sum(1 for r in u_results if r.get("card"))
        n_viol = sum(1 for r in u_results if (r.get("softness_violations") or []))
        log(f"[stage3-U] done: {n_ok}/{len(u_results)} parsed, {n_viol} with soft-lang violations -> {args.u_out}")
        if args.only_cluster is not None:
            print(json.dumps(u_results[0], ensure_ascii=False, indent=2))

    # -------------------- T --------------------
    if not args.skip_t:
        with open(args.t_in) as f:
            t_cands = [json.loads(l) for l in f if l.strip()]
        if args.limit:
            t_cands = t_cands[: args.limit]
        # Load records index for exemplar lookup.
        recs_by_id = {}
        with open(RECORDS_IN) as f:
            for line in f:
                r = json.loads(line)
                recs_by_id[r["record_id"]] = r
        log(f"[stage3-T] phrasing {len(t_cands)} T candidates ({len(recs_by_id)} records available)")
        t_results = [None] * len(t_cands)

        def _t(i_c):
            i, c = i_c
            t_results[i] = phrase_t_one(c, recs_by_id, include_trace=args.include_trace)
            r = t_results[i]
            card = r.get("card") or {}
            log(
                f"  [T w={r.get('w'):>4}] {r.get('kind'):<15} "
                f"chain={r.get('chain')[:50]:<52} name={card.get('name','?')!r} "
                f"soft_viol={len(r.get('softness_violations') or [])} err={r.get('error') is not None}"
            )

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(_t, list(enumerate(t_cands))))
        with open(args.t_out, "w") as f:
            for r in t_results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ok = sum(1 for r in t_results if r.get("card"))
        n_viol = sum(1 for r in t_results if (r.get("softness_violations") or []))
        log(f"[stage3-T] done: {n_ok}/{len(t_results)} parsed, {n_viol} with soft-lang violations -> {args.t_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
