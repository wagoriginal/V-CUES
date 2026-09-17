"""Stage 4 — assemble single SKILL.md + evidence.jsonl.

Reads:
  stage3_outputs/u_cards.jsonl   (24 U cards)
  stage3_outputs/t_cards.jsonl   (16 T cards, will filter to ~7)
  stage2_outputs/u_clusters_final.jsonl   (for exemplar record_id lists)
  stage1_outputs/records.jsonl            (evidence bodies)

Writes:
  <memory_bank>/SKILL.md           single-file skill
  <memory_bank>/evidence.jsonl     E, kept out of SKILL.md per plan
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOMAIN_U_CARDS = ROOT / "stage3_outputs" / "domain_u_cards.jsonl"
T_CARDS = ROOT / "stage3_outputs" / "t_cards.jsonl"
U_CLUSTERS = ROOT / "stage2_outputs" / "u_clusters_final.jsonl"
RECORDS = ROOT / "stage1_outputs" / "records.jsonl"

DEFAULT_OUT_DIR = Path(os.environ.get("PRISM_SKILL_OUT_DIR", ROOT / "release_outputs" / "exp_method_v2_nudge"))

# Mining vocab -> runtime vocab. Runtime whitelist (see eval/ours/run_smoke3arm.py
# ENABLED_TOOLS) = {web_search, image_search, visit, code_interpreter}. Mining
# stage records `text_search` as the corpus name for open web queries.
#
# `preserve` = True keeps the original mining name as a qualifier so the
# specific operation stays visible in the rendered chain (e.g.
# `crop` -> `code_interpreter[crop]`). Use it when the runtime tool is
# strictly more general than the mining verb. Pure renames (`text_search`
# and `web_search` are the same tool) set preserve=False.
TOOL_NAME_REMAP = {
    "text_search":    {"to": "web_search",       "preserve": False},
    "crop":           {"to": "code_interpreter", "preserve": True},
    "layout_parsing": {"to": "code_interpreter", "preserve": True},
}

# LLM endpoint (reuses stage3 env). Only used by the D-authoring call.
_BASE_URL = os.environ.get("REASONING_END_POINT") or "https://api.openai.com/v1"
_MODEL = os.environ.get("REASONING_MODEL_NAME") or "gpt-4o-mini"
_API_KEY = os.environ.get("REASONING_API_KEY") or os.environ.get("EXPERIENCE_API_KEY")


def _norm_tax(t):
    # DEPRECATED: single-label taxonomy replaced by free-form analysis_tags list.
    # Kept as no-op to avoid touching call sites that were removed.
    return t

HARD_MODAL_RE = re.compile(
    r"\b(must|always|never|required|shall|have to|has to|had to)\b|σ\s*[≥>=]", re.IGNORECASE
)


def rows(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


# --------------------------- U section ---------------------------

def rename_duplicate_names(u_cards: list[dict]) -> None:
    """Mutates cards in place to guarantee unique names.

    Second and later occurrences get a domain-suffix or cluster-id suffix.
    """
    seen: dict[str, list[int]] = {}
    for i, uc in enumerate(u_cards):
        name = uc["card"]["name"]
        seen.setdefault(name, []).append(i)
    for name, idxs in seen.items():
        if len(idxs) <= 1:
            continue
        # Pick a distinguishing suffix per card: dominant domain, else cluster id.
        for k, i in enumerate(idxs):
            if k == 0:
                continue  # first keeps original name
            uc = u_cards[i]
            dd = uc.get("domain_distribution") or {}
            dom = max(dd.items(), key=lambda kv: kv[1])[0] if dd else None
            suffix = dom if dom else f"c{uc['cluster_id']}"
            uc["card"]["name"] = f"{name}__{suffix}"


U_DEDUP_SYSTEM = (
    "You are consolidating a set of advisory `U` cards for a multimodal search "
    "agent. Each card nudges the agent on HOW to ground an (image, question) case "
    "— what to anchor on, what evidence the question really needs, what failure to "
    "avoid. The cards were mined bottom-up from separate trajectory clusters, so "
    "some are NEAR-DUPLICATES: they describe the same underlying cue-utilization pattern "
    "even though their surface wording or the specific visual domain differs.\n\n"
    "Your job: judge the WHOLE set at once and report which cards are near-duplicates "
    "of each other, so they can be merged into one.\n\n"
    "Two cards are near-duplicates when an agent reading both would get the same "
    "actionable nudge — same anchor logic, same evidence need, same failure warned "
    "against — differing only in the concrete subject (a palace vs a bridge vs a "
    "monument is still 'ground a depicted structure's identity/attribute externally'). "
    "Do NOT merge cards that give genuinely different guidance (e.g. 'verify a "
    "person's identity' vs 'classify an artwork's style' vs 'assess whether the image "
    "alone is visually sufficient') just because they share a domain.\n\n"
    "Be conservative: when in doubt, keep cards separate. Merging distinct guidance "
    "is worse than leaving a mild redundancy. In particular, do NOT merge across "
    "different cue-utilization TARGETS just because both need external verification — e.g. "
    "verifying a PERSON's identity, classifying an ARTWORK's style, naming a BUILDING/"
    "venue/monument, identifying a VEHICLE, a biological SPECIES, or judging whether "
    "the image alone is visually SUFFICIENT are each distinct nudges and should stay "
    "separate even though all of them 'ground something externally'.\n\n"
    "For each duplicate GROUP (size >= 2), pick the single card that should be KEPT "
    "as the representative — prefer the one whose wording is the most general and "
    "covers the group best. Singletons need not be reported.\n\n"
    "Output JSON only, no code fence, no commentary:\n"
    "{\n"
    '  "groups": [\n'
    '    {"keep": "U-03", "merge": ["U-09"], "reason": "<<= 12 words>"},\n'
    '    ...\n'
    "  ]\n"
    "}\n"
    "Keep every `reason` under 12 words. Every id in `keep`/`merge` must be one of "
    "the ids shown. A card id may appear in at most one group. Empty `groups` is a "
    "valid answer if nothing is a near-duplicate.\n\n"
    "Begin your reply with the character `{` and end it with `}`. Do NOT write any "
    "analysis, deliberation, or step-by-step reasoning before or after the JSON — "
    "decide silently and emit only the final JSON object."
)


def _render_u_cards_for_dedup(u_cards: list[dict]) -> str:
    lines = []
    for i, uc in enumerate(u_cards):
        c = uc.get("card") or {}
        lines.append(
            f"[U-{i:02d}] name: {c.get('name','')}\n"
            f"    when: {c.get('when','').strip()}\n"
            f"    consider: {c.get('consider','').strip()}\n"
            f"    avoid: {c.get('avoid','').strip()}"
        )
    return "\n".join(lines)


def _fold_card(keep: dict, drop: dict) -> None:
    """Fold `drop`'s provenance into `keep` in place. Text of `keep` is untouched."""
    keep["size"] = int(keep.get("size") or 0) + int(drop.get("size") or 0)
    agg = Counter(keep.get("domain_distribution") or {})
    for k, v in (drop.get("domain_distribution") or {}).items():
        agg[k] += v
    keep["domain_distribution"] = dict(agg)
    ev = list(keep.get("evidence_record_ids") or [])
    for rid in (drop.get("evidence_record_ids") or []):
        if rid not in ev:
            ev.append(rid)
    keep["evidence_record_ids"] = ev
    merged_ids = keep.setdefault("merged_cluster_ids", [])
    for cid in [drop.get("cluster_id")] + list(drop.get("merged_cluster_ids") or []):
        if cid is not None and cid not in merged_ids:
            merged_ids.append(cid)


def _extract_json_obj(raw: str) -> dict | None:
    """Best-effort parse of a single JSON object from an LLM reply.

    Handles code fences and surrounding prose by scanning for the first
    balanced `{...}` block. Returns None if nothing parses.
    """
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(s[start:i + 1])
                        except json.JSONDecodeError:
                            break
        start = s.find("{", start + 1)
    return None


def dedup_u_cards_llm(u_cards: list[dict], model: str = _MODEL) -> tuple[list[dict], list[dict]]:
    """LLM judges the whole U set at once and reports near-duplicate groups.

    Deterministic apply: keep the representative per group, fold the dropped
    cards' size / domain_distribution / evidence into it (no text rewrite, no
    information loss). Returns (kept_cards, applied_groups).
    """
    if len(u_cards) < 2:
        return u_cards, []
    user_text = (
        "Here are all U cards. Report near-duplicate groups per the rules.\n\n"
        + _render_u_cards_for_dedup(u_cards)
    )
    # Attempt 1: json_mode for models that support it
    try:
        raw = _call_llm(U_DEDUP_SYSTEM, user_text, model=model, max_tokens=8000,
                        json_mode=True)
    except RuntimeError as e:
        print(f"[stage4] U dedup: json_mode rejected ({e}), falling back to plain",
              flush=True)
        raw = ""
    parsed = _extract_json_obj(raw) if raw else None
    # Attempt 2: retry without json_mode (some models reject the param)
    if parsed is None or "groups" not in parsed:
        print("[stage4] U dedup: attempt 1 (json_mode) failed, retrying plain...",
              flush=True)
        raw = _call_llm(U_DEDUP_SYSTEM, user_text, model=model, max_tokens=8000,
                        json_mode=False)
        parsed = _extract_json_obj(raw)
    # Attempt 3: send the failed response back and ask for extraction
    if parsed is None or "groups" not in parsed:
        print("[stage4] U dedup: attempt 2 failed, trying extraction retry...",
              flush=True)
        extract_prompt = (
            "The following text contains a deduplication analysis. Extract ONLY "
            "the final merge decisions as JSON matching this schema exactly:\n"
            '{"groups": [{"keep": "U-XX", "merge": ["U-YY"], "reason": "..."}]}\n'
            "If no merges were decided, return {\"groups\": []}.\n"
            "Output ONLY the JSON object, nothing else.\n\n"
            "---\n" + raw[-3000:]
        )
        raw2 = _call_llm(
            "You extract structured JSON from text. Output only valid JSON.",
            extract_prompt, model=model, max_tokens=4000, json_mode=True)
        parsed = _extract_json_obj(raw2)
    if parsed is None or "groups" not in parsed:
        print("[stage4] U dedup: all attempts failed; skipping merge.\n"
              f"    raw head: {raw[:300]!r}\n"
              f"    raw tail: {raw[-200:]!r}")
        return u_cards, []
    groups = parsed.get("groups") or []

    def _idx(tag: str) -> int | None:
        m = re.match(r"^\s*U-(\d+)\s*$", str(tag))
        if not m:
            return None
        i = int(m.group(1))
        return i if 0 <= i < len(u_cards) else None

    dropped_idxs: set[int] = set()
    applied: list[dict] = []
    for g in groups:
        keep_i = _idx(g.get("keep"))
        if keep_i is None or keep_i in dropped_idxs:
            continue
        merge_is = []
        for tag in (g.get("merge") or []):
            j = _idx(tag)
            if j is None or j == keep_i or j in dropped_idxs:
                continue
            merge_is.append(j)
        if not merge_is:
            continue
        for j in merge_is:
            _fold_card(u_cards[keep_i], u_cards[j])
            dropped_idxs.add(j)
        applied.append({
            "keep": u_cards[keep_i]["card"]["name"],
            "merged": [u_cards[j]["card"]["name"] for j in merge_is],
            "reason": str(g.get("reason", "")).strip(),
        })
    kept = [uc for i, uc in enumerate(u_cards) if i not in dropped_idxs]
    return kept, applied


def build_u_evidence(u_cards: list[dict], clusters: dict, records_by_id: dict) -> dict:
    """For each U card, return {name: [record_id, ...]} from the parent cluster's exemplars."""
    evid: dict[str, list[str]] = {}
    for uc in u_cards:
        cid = uc["cluster_id"]
        c = clusters.get(cid)
        if not c:
            evid[uc["card"]["name"]] = uc.get("evidence_record_ids") or []
            continue
        rid_list = [ex["record_id"] for ex in c.get("exemplars", [])[:5]
                    if ex.get("record_id") in records_by_id]
        evid[uc["card"]["name"]] = rid_list
    return evid


def _remap_body_text(text: str) -> str:
    """Apply TOOL_NAME_REMAP to natural-language card body text.

    Replaces mining-time tool names (e.g. 'text_search', 'a text search')
    with their runtime equivalents ('web_search', 'a web search').
    """
    for mining_name, rule in TOOL_NAME_REMAP.items():
        if rule.get("preserve"):
            continue
        runtime_name = rule["to"]
        text = text.replace(mining_name, runtime_name)
        # Also handle natural-language form (space-separated)
        nl_mining = mining_name.replace("_", " ")
        nl_runtime = runtime_name.replace("_", " ")
        text = text.replace(nl_mining, nl_runtime)
    return text


def format_u_section(u_cards: list[dict], u_evidence: dict,
                     header: str, gloss: str,
                     start_idx: int = 1,
                     sort_key=None) -> tuple[str, int]:
    """Format one U section. Returns (markdown, next_index).

    `sort_key(uc) -> sortable` controls card ordering; default is by -size.
    Runtime version: no yaml metadata block, no evidence line.
    """
    if sort_key is None:
        sort_key = lambda uc: -uc.get("size", 0)
    lines: list[str] = [header + "\n"]
    if gloss:
        lines.append(gloss + "\n")
    ordered = sorted(u_cards, key=sort_key)
    idx = start_idx
    for uc in ordered:
        card = uc["card"]
        lines.append(f"### U-{idx:02d} — {card['name']}")
        lines.append(f"**when**: {_remap_body_text(card['when'])}")
        lines.append("")
        lines.append(f"**consider**: {_remap_body_text(card['consider'])}")
        lines.append("")
        lines.append(f"**avoid**: {_remap_body_text(card['avoid'])}")
        hn = (card.get("heterogeneous_note") or "").strip()
        if hn:
            lines.append("")
            lines.append(f"*Note*: {hn}")
        lines.append("")
        idx += 1
    return "\n".join(lines), idx


DOMAIN_U_GLOSS = (
    "> Domain-specific instance-level observations mined bottom-up from\n"
    "> KMeans clusters over VFP + KGAP + execution traces, plus Stage 2.6\n"
    "> sub-cluster splits of visually-incoherent parents. `w` is the number\n"
    "> of source trajectories supporting each cluster."
)


# --------------------------- T section ---------------------------

def remap_chain_tools(chain: str) -> str:
    """Map mining tool names to the runtime tool namespace (ENABLED_TOOLS).

    When the runtime tool is strictly more general than the mining verb
    (e.g. `crop` -> `code_interpreter`), the original mining name is preserved
    as a qualifier so the specific operation stays visible:
    `crop` -> `code_interpreter[crop]`. For pure renames (`text_search` ->
    `web_search`), no qualifier is added. Any pre-existing qualifier is
    merged: `crop[fast]` -> `code_interpreter[crop-fast]`.
    """
    steps = [s.strip() for s in chain.split("->")]
    out = []
    for s in steps:
        m = re.match(r"^([a-z_]+)(?:\[(.*)\])?$", s)
        if not m:
            out.append(s)
            continue
        base, qual = m.group(1), m.group(2)
        rule = TOOL_NAME_REMAP.get(base)
        if rule is None:
            out.append(f"{base}[{qual}]" if qual else base)
            continue
        mapped = rule["to"]
        preserve = rule.get("preserve", False)
        if preserve:
            new_qual = f"{base}-{qual}" if qual else base
        else:
            new_qual = qual  # pure rename: keep any pre-existing qualifier only
        out.append(f"{mapped}[{new_qual}]" if new_qual else mapped)
    return " -> ".join(out)


def filter_t_cards(t_cards: list[dict]) -> list[dict]:
    """Reduce 16 T candidates to ~7 semantically-distinct hints.

    Group by (structural signature, decorator signature) where:
      - structural: chain with adjacent repeats collapsed to one token, qualifiers stripped
      - decorator: whether the chain uses `[refined]` or `[after_crop]` at all

    Within each group, pick the representative that carries the most weight, sum the
    weights across the group (so escalation variants roll up), aggregate domain
    distributions. Then filter groups with total weight < min_weight.
    """
    MIN_WEIGHT = 20

    def structural_key(chain: str) -> tuple[str, str]:
        steps = [s.strip() for s in chain.split("->")]
        # strip qualifiers to get bare skeleton
        bare = [re.sub(r"\[.*?\]", "", s) for s in steps]
        # collapse adjacent repeats to `step(rep+)`
        collapsed: list[str] = []
        for s in bare:
            if collapsed and re.sub(r"\(rep\+\)$", "", collapsed[-1]) == s:
                if not collapsed[-1].endswith("(rep+)"):
                    collapsed[-1] = f"{s}(rep+)"
            else:
                collapsed.append(s)
        structural = " -> ".join(collapsed)
        # decorator flag = any qualifier present
        deco = "refined" if any("[refined]" in s for s in steps) else \
               ("after_crop" if any("[after_crop]" in s for s in steps) else "bare")
        return structural, deco

    groups: dict[tuple[str, str], list[dict]] = {}
    for t in t_cards:
        # Canonicalize chain to runtime tool namespace before grouping so that
        # e.g. `text_search -> visit` and `web_search -> visit` roll up together.
        t = dict(t)
        t["chain"] = remap_chain_tools(t["chain"])
        key = structural_key(t["chain"])
        groups.setdefault(key, []).append(t)

    # Further collapse: if the same structural key has both "bare" and a decorated
    # variant, treat the decorated variant as more informative and roll bare into it.
    struct_groups: dict[str, list[tuple[str, list[dict]]]] = {}
    for (struct, deco), items in groups.items():
        struct_groups.setdefault(struct, []).append((deco, items))

    merged: list[dict] = []
    for struct, deco_items in struct_groups.items():
        # pick the decorated variant if any, else bare
        decorated = [items for deco, items in deco_items if deco != "bare"]
        bare = [items for deco, items in deco_items if deco == "bare"]
        pool: list[dict] = []
        for items in (decorated or bare):
            pool.extend(items)
        # also include weights from bare when we picked decorated
        if decorated and bare:
            for items in bare:
                pool.extend(items)
        # pick representative = heaviest
        primary = max(pool, key=lambda t: t["w"])
        primary = dict(primary)
        primary["w"] = sum(t["w"] for t in pool)
        primary["merged_from"] = sorted({remap_chain_tools(t["chain"]) for t in pool})
        agg = Counter()
        for t in pool:
            for k, v in (t.get("domain_distribution") or {}).items():
                agg[k] += v
        primary["domain_distribution"] = dict(agg)
        primary["structural_signature"] = struct
        merged.append(primary)

    merged = [m for m in merged if m["w"] >= MIN_WEIGHT]
    merged.sort(key=lambda t: -t["w"])
    return merged


def format_t_section(t_cards_filtered: list[dict]) -> str:
    lines = ["# T — Tool-use hints\n"]
    lines.append(
        "Thin completeness slot: tool-chain patterns that recurred across successful "
        "trajectories in the source corpus. T is intentionally sparse — read `U` first; "
        "these hints are only there to give the acting agent a sense of the shapes that "
        "have worked before, not to prescribe a call sequence. Chains are written in the "
        "runtime tool namespace (`web_search`, `image_search`, `visit`, `code_interpreter`).\n"
    )
    for idx, tc in enumerate(t_cards_filtered, start=1):
        card = tc["card"]
        card_name = _remap_body_text(card['name'])
        lines.append(f"### T-{idx:02d} — {card_name}")
        lines.append(f"**when**: {_remap_body_text(card['when'])}")
        lines.append("")
        lines.append(f"**consider**: {_remap_body_text(card['consider'])}")
        lines.append("")
        lines.append(f"**avoid**: {_remap_body_text(card['avoid'])}")
        lines.append("")
    return "\n".join(lines)


# --------------------------- D + frontmatter ---------------------------

D_SYSTEM = (
    "You are writing the `# D — Activation` section of a skill file. Its job is to "
    "tell an acting agent WHEN to load this skill, based on the situational nudges "
    "(U cards) and tool-chain hints (T cards) that follow. The agent will read D "
    "first; it must be short, concrete, and derived from the cards — not from "
    "outside knowledge.\n\n"
    "IMPORTANT: write D at a GENERAL level. Do NOT enumerate the specific visual "
    "domains that happen to appear in the U cards (e.g. 'architectural structures, "
    "historical artifacts, natural specimens, academic figures'). The skill will be "
    "used on unseen situations too, and hard-coding today's domain mix into D would "
    "wrongly narrow activation. Instead, describe the shared SHAPE of the (image, "
    "question) tasks the cards address — what the question is asking FOR (a name, "
    "an attribute, an external fact) and why the answer is unlikely to be reliably "
    "derivable from pixels or parametric memory alone.\n\n"
    "Write in soft, advisory language. Do not use hard modals (must / always / never "
    "/ required / shall). Do not list statistics, mining details, or model names. Do "
    "not mention U or T card ids. Do not invent capabilities the cards do not "
    "describe.\n\n"
    "Structure:\n"
    "- Paragraph 1: one or two sentences naming the abstract (image, question) "
    "situation this skill activates on. Use general vocabulary: 'a specific named "
    "fact or discrete attribute', 'external fact about a depicted subject', etc. — "
    "not the specific domain nouns from the U cards.\n"
    "- Paragraph 2: 4-7 bullet points of GENERIC question shapes (e.g. 'What is "
    "the name of X?', 'Where was this taken?', 'Which model / edition / season?'). "
    "The bullets are TEMPLATES, not descriptions of the U card topics.\n"
    "- Paragraph 3: one or two sentences noting that U cards are soft perspectives "
    "on visual-cue utilization and T cards are broad tool-use patterns, and that all cards are "
    "advisory — no fixed schedule, no forced answer / abstain.\n\n"
    "Output the section body only, starting with `# D — Activation` on its own line. "
    "No frontmatter, no code fences."
)


DESCRIPTION_SYSTEM = (
    "You are writing the `description:` field of a skill file's YAML frontmatter. "
    "It is a 4-6 line prose blurb read by the mentor/router BEFORE the skill is "
    "loaded, to decide whether this skill is relevant to a new (image, question) "
    "case.\n\n"
    "The description should:\n"
    "- Say what kind of agent this skill serves (a multimodal search agent handling "
    "image-question tasks) and what class of task it targets, at a general level.\n"
    "- Briefly say what U cards and T cards contribute (visual-cue utilization "
    "perspectives; tool-chain hints) without naming card ids or specific domains.\n"
    "- End with a one-line reminder that no card imposes a threshold, fixed tool "
    "schedule, or forced answer / abstain.\n\n"
    "IMPORTANT: do NOT mention pipeline internals — no KMeans, no VFP, no KGAP, no "
    "cluster counts, no model names, no `bottom-up mined from ...` phrasing. Do "
    "NOT enumerate the specific visual domains that happen to appear in the U cards "
    "(architectural structures, artworks, species, etc.); the description will be "
    "used on unseen domains too. Use soft, advisory language. No hard modals.\n\n"
    "Output the description body only (raw text). Do NOT include the `description: "
    "|` header, do NOT include leading spaces for YAML indentation, do NOT wrap in "
    "code fences. Just the paragraph text on 4-6 lines."
)


def _summarize_cards_for_d(u_cards: list[dict], t_cards: list[dict]) -> str:
    lines = ["## U cards (situational nudges)"]
    for uc in u_cards:
        c = uc.get("card") or {}
        lines.append(f"- {c.get('name','')}: when={c.get('when','').strip()}")
    lines.append("")
    lines.append("## T cards (tool-chain hints)")
    for tc in t_cards:
        c = tc.get("card") or {}
        lines.append(f"- {c.get('name','')} ({tc.get('chain','')}): when={c.get('when','').strip()}")
    return "\n".join(lines)


def _call_llm(system_prompt: str, user_text: str, model: str = _MODEL,
              max_tokens: int = 4000, timeout: int = 240, max_retries: int = 4,
              json_mode: bool = False) -> str:
    if not _API_KEY:
        raise RuntimeError("REASONING_API_KEY / EXPERIENCE_API_KEY not set")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    body = json.dumps(payload).encode()
    import time
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                _BASE_URL + "/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {_API_KEY}",
                         "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                result = json.loads(r.read().decode())
                msg = (result.get("choices") or [{}])[0].get("message") or {}
                return (msg.get("content") or "").strip()
        except urllib.error.HTTPError as e:
            err = e.read().decode(errors="replace")[:400]
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise RuntimeError(f"D-authoring HTTP {e.code}: {err}") from e
        except Exception:
            if attempt < max_retries:
                time.sleep(min(20, 2 ** attempt))
                continue
            raise
    raise RuntimeError("D-authoring max retries exceeded")


def author_d_section(u_cards: list[dict], t_cards: list[dict],
                     model: str = _MODEL) -> str:
    user_text = (
        "Below are all U and T cards from the skill. Write the `# D — Activation` "
        "section that will precede them. Remember: keep D GENERIC — do not "
        "enumerate the specific domain nouns that happen to appear in these cards.\n\n"
        + _summarize_cards_for_d(u_cards, t_cards)
    )
    body = _call_llm(D_SYSTEM, user_text, model=model)
    if body.startswith("```"):
        body = re.sub(r"^```(?:markdown)?", "", body).strip()
        body = re.sub(r"```$", "", body).strip()
    if not body.lstrip().startswith("# D"):
        body = "# D — Activation\n\n" + body
    return body.rstrip() + "\n"


def author_description(u_cards: list[dict], t_cards: list[dict],
                       model: str = _MODEL) -> str:
    """Author the frontmatter `description:` body (4-6 lines, no leading spaces)."""
    user_text = (
        "Below are all U and T cards from the skill. Write the YAML `description:` "
        "prose blurb (4-6 lines) that will sit in the frontmatter. Keep it GENERIC "
        "and free of pipeline internals.\n\n"
        + _summarize_cards_for_d(u_cards, t_cards)
    )
    body = _call_llm(DESCRIPTION_SYSTEM, user_text, model=model)
    if body.startswith("```"):
        body = re.sub(r"^```(?:markdown|yaml)?", "", body).strip()
        body = re.sub(r"```$", "", body).strip()
    # Strip any accidental `description: |` header the LLM may add.
    body = re.sub(r"^\s*description:\s*\|?\s*\n", "", body)
    # Re-indent every line with two spaces to conform to YAML block-scalar under
    # `description: |`.
    return "\n".join(f"  {ln}" if ln.strip() else "" for ln in body.rstrip().splitlines()) + "\n"


def build_skill_md(domain_u: list[dict], t_cards: list[dict],
                   u_evidence: dict, meta: dict,
                   skill_name: str = "the method-Nudge-v2",
                   d_model: str | None = None) -> str:
    model = d_model or _MODEL
    description = author_description(domain_u, t_cards, model=model)
    frontmatter = (
        "---\n"
        f"name: {skill_name}\n"
        "version: 0.2\n"
        "description: |\n"
        + description
        + "---\n\n"
    )
    d_section = author_d_section(domain_u, t_cards, model=model)
    domain_md, _ = format_u_section(
        domain_u, u_evidence,
        header="# U — Visual-Cue Utilization Patterns",
        gloss="",
        start_idx=1,
    )
    return "".join([frontmatter, d_section, "\n", domain_md, "\n", format_t_section(t_cards)])


def audit_softness_md(text: str) -> list[tuple[int, str]]:
    """Scan MD text for hard modals that slipped past Stage 3."""
    hits = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("#") or line.startswith("```"):
            continue
        # skip yaml block content between fences — cheap heuristic: skip lines that look like `key: value`
        if re.match(r"^\s*\w[\w_]*: ", line):
            continue
        for m in HARD_MODAL_RE.finditer(line):
            hits.append((lineno, m.group()))
    return hits


# --------------------------- main ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--domain-u-cards", default=str(DOMAIN_U_CARDS))
    ap.add_argument("--t-cards", default=str(T_CARDS))
    ap.add_argument("--skill-name", default="the method-Nudge-v2")
    ap.add_argument("--authoring-model", default="gemini-3.1-pro-preview (VLM for U, text-LLM for T)")
    ap.add_argument("--no-u-dedup", action="store_true",
                    help="Skip the LLM whole-set U-card near-duplicate merge step")
    ap.add_argument("--dedup-model", default=_MODEL,
                    help="Model for the U-card dedup judgement (default: REASONING_MODEL_NAME)")
    args = ap.parse_args()

    domain_u = rows(Path(args.domain_u_cards))
    t_cards = rows(Path(args.t_cards))
    clusters = {c["cluster_id"]: c for c in rows(U_CLUSTERS)}
    records_by_id = {}
    for r in rows(RECORDS):
        records_by_id[r["record_id"]] = r

    domain_u = [uc for uc in domain_u if uc.get("card")]
    t_cards = [tc for tc in t_cards if tc.get("card")]

    # Drop cards whose retry left hard modals in place.
    def _soft(uc):
        return not (uc.get("softness_violations") or [])
    n_domain_before = len(domain_u)
    domain_u = [uc for uc in domain_u if _soft(uc)]
    dropped = n_domain_before - len(domain_u)

    dedup_groups: list[dict] = []
    n_before_dedup = len(domain_u)
    if not args.no_u_dedup:
        domain_u, dedup_groups = dedup_u_cards_llm(domain_u, model=args.dedup_model)

    rename_duplicate_names(domain_u)
    u_evidence = build_u_evidence(domain_u, clusters, records_by_id)
    t_filtered = filter_t_cards(t_cards)

    n_trajectories = len(records_by_id)
    n_domains = len({r["domain"] for r in records_by_id.values()})
    meta = {
        "n_trajectories_mined": n_trajectories,
        "n_domains": n_domains,
        "n_cards_U_domain": len(domain_u),
        "n_cards_T": len(t_filtered),
        "authoring_model": args.authoring_model,
        "kmeans_k": len(clusters),
    }

    md = build_skill_md(domain_u, t_filtered, u_evidence, meta,
                        skill_name=args.skill_name)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skill_path = out_dir / "SKILL.md"
    ev_path = out_dir / "evidence.jsonl"

    skill_path.write_text(md)

    with ev_path.open("w") as f:
        for uc in domain_u:
            name = uc["card"]["name"]
            rid_list = u_evidence.get(name, [])
            recs = []
            for rid in rid_list:
                r = records_by_id.get(rid)
                if not r:
                    continue
                recs.append({
                    "record_id": rid,
                    "domain": r["domain"],
                    "question": r["question"],
                    "image_path": r["image_path"],
                    "vfp": r.get("vfp"),
                    "kgap": r.get("kgap"),
                    "tool_call_sequence": r.get("tool_call_sequence"),
                    "final_answer": r.get("final_answer"),
                })
            f.write(json.dumps({
                "u_card_name": name,
                "cluster_id": uc["cluster_id"],
                "origin": uc.get("origin"),
                "analysis_tags": (uc.get("card", {}).get("analysis_tags") or []),
                "size": uc.get("size"),
                "records": recs,
            }, ensure_ascii=False) + "\n")

    hits = audit_softness_md(md)
    print(f"[stage4] wrote {skill_path}  ({len(md):,} chars)")
    print(f"[stage4] wrote {ev_path}     (per-card evidence)")
    print(f"[stage4] U domain: {len(domain_u)}   "
          f"T: {len(t_filtered)} (from {len(t_cards)} candidates)")
    if not args.no_u_dedup:
        n_merged = n_before_dedup - len(domain_u)
        if dedup_groups:
            print(f"[stage4] U dedup (LLM whole-set): {n_before_dedup} -> {len(domain_u)} "
                  f"({n_merged} merged across {len(dedup_groups)} group(s))")
            for g in dedup_groups:
                print(f"    keep '{g['keep']}' <- {g['merged']}  ({g['reason']})")
        else:
            print(f"[stage4] U dedup (LLM whole-set): no near-duplicates found ({len(domain_u)} kept)")
    if dropped:
        print(f"[stage4] dropped {dropped} U cards for post-retry hard-modal violations")
    if hits:
        print(f"[stage4] WARNING — {len(hits)} hard-modal occurrences slipped past Stage 3:")
        for ln, tok in hits[:20]:
            print(f"    line {ln}: {tok!r}")
    else:
        print("[stage4] soft-language audit: clean ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    