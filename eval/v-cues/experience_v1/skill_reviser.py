"""Patch-based skill revision using benchmark-local experience data."""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..llm import call_llm
from .library import ExperienceLibrary


FRONTMATTER_RE = re.compile(r"^---\n(.*?\n)---\n", re.DOTALL)
JSON_BLOB_RE = re.compile(r"\{.*\}", re.DOTALL)
SECTION_HEADER_RE = re.compile(r"^# (?P<letter>[DUT]) — .*$", re.MULTILINE)
_CARD_ID_RE = re.compile(r"^### ([UT])-(\d+)\b", re.MULTILINE)


REVISER_PROMPT = """You are consolidating a benchmark-local Experience library into a compact patch on the CURRENT advisory skill S. S is derived from an authored baseline S_0 by applying prior refresh patches (0 patches on the first refresh — in that case S is exactly S_0). You will see S rendered in full below; treat S as the state to edit. Your ops become the next patch appended to the log; you may edit or retire cards that prior patches added.

You will receive:
  - The current skill body S (verbatim), containing D / U / T sections. Each card is `### U-XX — <name>` or `### T-XX — <name>` followed by a yaml block, `**when**` / `**consider**` / `**avoid**`, and italic trailers. Cards added by prior patches carry `origin: e_v11_consolidated` in their yaml block.
  - A ranked list of Experience entries mined on this benchmark's own train split. Each has `visual_case_cue`, `lesson`, `source_qids` (which sample(s) it came from), and a usage `hits` count (how often the mentor picked it in prior batches).

## Task

Produce a small ops list that improves S for this benchmark.

## Consolidation is mandatory

  1. Do NOT produce one card per E entry.
  2. Group E entries whose `visual_case_cue` AND `lesson` describe the same underlying cue-utilization pattern. Consolidate a group into ONE new card OR ONE edit on an existing card.
  3. **A new card requires the UNION of source_qids across the supporting E entries to contain ≥ {MIN_QIDS} distinct qids.** A group of 5 entries all coming from the same qid does NOT justify a new card — it means one sample generated 5 near-duplicate lessons. If a pattern is only supported by a single qid (even with high hits or many entries), prefer editing an existing card's `avoid` or `when` — do not author a standalone new card.
  4. Do not re-consolidate patterns that prior patches already folded. Each prior-patch card lists its `source_eids` in the yaml block; if a candidate group's E entries are already covered there, skip (or propose an edit only if new evidence strictly extends the coverage).

## Route each group to U or T

  * U (visual-cue utilization): the group is about *what visual information to carry forward and why* — which cues matter, what task role they play (identification, disambiguation, evidence anchor, search constraint), what they cannot establish, and what misinterpretation to avoid. If the lesson remains meaningful without naming any tool, it belongs in U.
  * T (tool side): the group is about *how to operationally acquire evidence* — which tool first, when to refine a query, when to visit a source, when to isolate a region, fallback strategies. If the lesson's core content depends on specific tools, call order, or query construction mechanics, it belongs in T.

## Card shape (must match S exactly)

For every `add_U` / `add_T` op, `card_md` MUST be:

    ### {{ID}} — {{snake_case_name}}
    ```yaml
    origin: e_v11_consolidated
    source_eids: [E0XX, E0XX, ...]
    source_qids: [<qid>, <qid>, ...]   # union across supporting entries; must have ≥ {MIN_QIDS} distinct
    w: <sum of hits across source_eids>
    ```
    **when**: <one paragraph soft trigger, drawn from the common visual_case_cue of the group>

    **consider**: <one paragraph soft observation, drawn from the common lesson of the group>

    **avoid**: <one paragraph naming the specific failure the group warns against>

    *consolidation_note*: <one line: which E ids fed this card and why the pattern is stable across qids>

    *evidence*: <comma-separated source_qids drawn from the supporting E entries>

For `edit_U` / `edit_T`, `new_card_md` MUST be the FULL replacement card, preserving the original `### U-XX — <name>` header and original yaml block, but with `**when**` / `**consider**` / `**avoid**` clauses amended. Add a line `*e_v11_amendment*: consolidated from [E0XX, E0XX] — <one line reason>` above the original italic trailers.

## Card numbering

Number new cards sequentially starting from:
  - first new U card → {NEXT_U_ID}
  - first new T card → {NEXT_T_ID}

These are computed by scanning S (which already includes prior-patch cards), so numbering is monotonic across batches.

## Retire

Retire a card ONLY when a consolidated group directly contradicts it (S says "prefer X" and the group says "prefer not-X" for the same case shape). Do NOT retire for topical overlap alone. Provide a `reason` naming the contradicting E ids. Retiring prior-patch cards is allowed and expected when the new batch's evidence supersedes them.

## Current skill S (verbatim, do not paraphrase)

{S0_BODY}

## Retained Experience entries (ranked by usage hits during train adaptation; recent entries broken by sample_index)

{EXPERIENCES}

## Slots you must respect

NEXT_U_ID: {NEXT_U_ID}
NEXT_T_ID: {NEXT_T_ID}
MIN_QIDS:  {MIN_QIDS}

## Output shape (JSON only, no code fence, no commentary)

{{
  "consolidation_summary": "<3-6 line prose: which groups of E entries you identified, and how you routed each group (new U / new T / edit / retire / drop). Note explicitly which groups you dropped because their source_qids union was < MIN_QIDS.>",
  "ops": [
    {{"op": "add_U",  "card_id": "U-<new_id>",       "card_md":     "<full markdown for the new U card in the shape above>"}},
    {{"op": "add_T",  "card_id": "T-<new_id>",       "card_md":     "<full markdown for the new T card>"}},
    {{"op": "edit_U", "card_id": "U-<existing_id>",  "new_card_md": "<full replacement of that U card>", "reason": "<one line>"}},
    {{"op": "edit_T", "card_id": "T-<existing_id>",  "new_card_md": "<full replacement of that T card>", "reason": "<one line>"}},
    {{"op": "retire", "card_id": "U-<existing_id>",  "reason": "<one line, must name the contradicting E ids>"}}
  ]
}}

Emit only ops you can defend. Empty `ops` (with only a `consolidation_summary`) is a valid, honest output.
"""


@dataclass
class ReviserResult:
    ops: List[Dict[str, Any]] = field(default_factory=list)
    consolidation_summary: str = ""
    raw: str = ""

    @property
    def retired_ids(self) -> List[str]:
        return [o["card_id"] for o in self.ops if o.get("op") == "retire"]

    @property
    def retire_reasons(self) -> Dict[str, str]:
        return {
            o["card_id"]: str(o.get("reason", ""))
            for o in self.ops if o.get("op") == "retire"
        }

    @property
    def added_ids(self) -> List[str]:
        return [
            o["card_id"] for o in self.ops if o.get("op") in ("add_U", "add_T")
        ]

    @property
    def edited_ids(self) -> List[str]:
        return [
            o["card_id"] for o in self.ops if o.get("op") in ("edit_U", "edit_T")
        ]


def _parse_json(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = JSON_BLOB_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def strip_frontmatter(md: str) -> Tuple[str, str]:
    m = FRONTMATTER_RE.match(md)
    if not m:
        return "", md
    return m.group(0), md[m.end():]


def _next_id(s0_body: str, letter: str) -> str:
    ids = [int(n) for l, n in _CARD_ID_RE.findall(s0_body) if l == letter]
    n = (max(ids) + 1) if ids else 1
    return f"{letter}-{n:02d}"


def _remove_card_by_id(md_body: str, card_id: str) -> str:
    pat = re.compile(
        rf"^### {re.escape(card_id)} — [^\n]*\n(?:(?!^#{{1,3}} ).*\n?)*",
        re.MULTILINE,
    )
    return pat.sub("", md_body)


def _replace_card_by_id(md_body: str, card_id: str, new_card_md: str) -> str:
    pat = re.compile(
        rf"^### {re.escape(card_id)} — [^\n]*\n(?:(?!^#{{1,3}} ).*\n?)*",
        re.MULTILINE,
    )
    m = pat.search(md_body)
    if not m:
        return md_body
    return md_body[:m.start()] + new_card_md.strip() + "\n\n" + md_body[m.end():]


def _append_to_section(md_body: str, section_letter: str, new_cards: List[str]) -> str:
    if not new_cards:
        return md_body
    matches = list(SECTION_HEADER_RE.finditer(md_body))
    for i, m in enumerate(matches):
        if m.group("letter") == section_letter:
            insert_pos = matches[i + 1].start() if i + 1 < len(matches) else len(md_body)
            # find last non-blank position before insert_pos
            prefix = md_body[:insert_pos].rstrip() + "\n\n"
            block = "\n\n".join(c.strip() for c in new_cards) + "\n\n"
            return prefix + block + md_body[insert_pos:]
    # section not found; fall back to appending with a fresh header
    header = {
        "U": "# U — Visual-Cue Utilization Patterns",
        "T": "# T — Tool-use hints",
    }[section_letter]
    block = "\n\n".join(c.strip() for c in new_cards)
    return md_body.rstrip() + f"\n\n{header}\n\n{block}\n"


def _rank_entries(
    lib: ExperienceLibrary,
    usage_stats: Dict[str, int],
    max_entries: int,
) -> List[Tuple[str, Dict[str, str], int, List[str], int]]:
    """Rank primary key: -hits, then -sample_index (recent first on tie), then eid.

    sample_index tiebreaker prevents early-entry starvation: on the first
    refresh after cold start, all hits are 0, so ordering falls back to
    "most recent E entries first" rather than "earliest E entries first".
    """
    def _key(kv):
        eid, _ = kv
        hits = int(usage_stats.get(eid, 0))
        sample_idx = int(lib.sidecar.get(eid, {}).get("sample_index", -1))
        return (-hits, -sample_idx, eid)

    ordered = sorted(lib.entries.items(), key=_key)
    out = []
    for eid, entry in ordered[:max_entries]:
        hits = int(usage_stats.get(eid, 0))
        source_qids = lib.sidecar.get(eid, {}).get("source_qids", []) or []
        sample_idx = int(lib.sidecar.get(eid, {}).get("sample_index", -1))
        out.append((eid, entry, hits, list(source_qids), sample_idx))
    return out


def _render_experiences(
    ranked: List[Tuple[str, Dict[str, str], int, List[str], int]],
) -> str:
    if not ranked:
        return "(no retained entries)"
    lines = []
    for eid, entry, hits, source_qids, sample_idx in ranked:
        lines.append(
            f"- [{eid}] hits={hits}  source_qids={source_qids}  sample_index={sample_idx}\n"
            f"    visual_case_cue: {entry.get('visual_case_cue', '').strip()}\n"
            f"    lesson: {entry.get('lesson', '').strip()}"
        )
    return "\n".join(lines)


def _validate_op(op: Dict[str, Any]) -> bool:
    kind = op.get("op")
    cid = str(op.get("card_id", ""))
    if kind in ("add_U", "add_T"):
        letter = "U" if kind == "add_U" else "T"
        if not re.match(rf"^{letter}-\d+$", cid):
            return False
        return bool(str(op.get("card_md", "")).strip())
    if kind in ("edit_U", "edit_T"):
        if not re.match(r"^(?:U|T)-\d+$", cid):
            return False
        return bool(str(op.get("new_card_md", "")).strip())
    if kind == "retire":
        return bool(re.match(r"^(?:U|T)-\d+$", cid))
    return False


def call_reviser(
    current_skill_md: str,
    lib: ExperienceLibrary,
    usage_stats: Dict[str, int],
    model_name: Optional[str] = None,
    max_entries: int = 120,
    min_qids_for_new_card: int = 2,
) -> ReviserResult:
    """Run reviser against CURRENT skill S_k (= Apply(S_0, prior patches))."""
    _, s_body = strip_frontmatter(current_skill_md)
    next_u = _next_id(s_body, "U")
    next_t = _next_id(s_body, "T")
    ranked = _rank_entries(lib, usage_stats, max_entries)
    prompt = REVISER_PROMPT.format(
        S0_BODY=s_body,
        EXPERIENCES=_render_experiences(ranked),
        NEXT_U_ID=next_u,
        NEXT_T_ID=next_t,
        MIN_QIDS=min_qids_for_new_card,
    )
    raw = call_llm(
        system="You consolidate an experience library into a small skill diff. Output JSON only.",
        user_text=prompt,
        image_paths=None,
        model_name=model_name,
        sampling={"temperature": 0.2, "top_p": 0.9, "max_tokens": 16000},
    )
    parsed = _parse_json(raw) or {}
    summary = str(parsed.get("consolidation_summary", "")).strip()
    raw_ops = parsed.get("ops", []) or []
    ops = [op for op in raw_ops if isinstance(op, dict) and _validate_op(op)]
    return ReviserResult(ops=ops, consolidation_summary=summary, raw=raw)


def compose_skill_b(
    s0_md: str,
    reviser_result: ReviserResult,
    frontmatter_override: Optional[str] = None,
) -> str:
    original_fm, body = strip_frontmatter(s0_md)

    # 1. retire (must precede edit / add so ids don't collide)
    for op in reviser_result.ops:
        if op.get("op") == "retire":
            body = _remove_card_by_id(body, op["card_id"])

    # 2. edit
    for op in reviser_result.ops:
        if op.get("op") in ("edit_U", "edit_T"):
            body = _replace_card_by_id(
                body, op["card_id"], str(op.get("new_card_md", ""))
            )

    # 3. add — collect per-section, then insert as one block
    add_u = [
        str(op.get("card_md", "")) for op in reviser_result.ops
        if op.get("op") == "add_U"
    ]
    add_t = [
        str(op.get("card_md", "")) for op in reviser_result.ops
        if op.get("op") == "add_T"
    ]
    body = _append_to_section(body, "U", add_u)
    body = _append_to_section(body, "T", add_t)

    body = re.sub(r"\n{3,}", "\n\n", body).rstrip() + "\n"
    fm = frontmatter_override if frontmatter_override is not None else original_fm
    return (fm.rstrip() + "\n\n" if fm else "") + body


def write_skill_b(
    out_path: str,
    current_skill_md: str,
    reviser_result: ReviserResult,
    frontmatter_override: Optional[str] = None,
) -> None:
    """Compose S_{k+1} = Apply(S_k, reviser_result.ops) and write to disk."""
    md = compose_skill_b(current_skill_md, reviser_result, frontmatter_override)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)


# ------------- patch log -------------------------------------------------

def append_patch_log(
    patch_log_path: str,
    patch: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(patch_log_path) or ".", exist_ok=True)
    with open(patch_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(patch, ensure_ascii=False) + "\n")


def load_patch_log(patch_log_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(patch_log_path):
        return []
    patches = []
    with open(patch_log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                patches.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return patches


def apply_patches_to_s0(s0_md: str, patches: List[Dict[str, Any]]) -> str:
    """Reconstruct S_k by replaying patches[0..k-1] on top of S_0.

    Not called on the online path (the loop composes incrementally). This is
    for post-hoc audit / reconstruction from patch_log.jsonl.
    """
    current = s0_md
    for p in patches:
        ops = p.get("ops", []) or []
        result = ReviserResult(ops=ops, consolidation_summary="", raw="")
        current = compose_skill_b(current, result)
    return current


def revise_and_save(
    current_skill_md: str,
    lib: ExperienceLibrary,
    usage_stats: Dict[str, int],
    out_path: str,
    model_name: Optional[str] = None,
    frontmatter_override: Optional[str] = None,
    audit_json_path: Optional[str] = None,
    patch_log_path: Optional[str] = None,
    batch_number: int = 0,
    min_qids_for_new_card: int = 2,
) -> ReviserResult:
    """Compute next patch and write:
        - out_path       : composed S_{k+1} = Apply(S_k, ops)
        - audit_json_path: full reviser response + parsed ops (per-batch audit)
        - patch_log_path : append one line = this patch (for cross-batch replay)
    """
    result = call_reviser(
        current_skill_md, lib, usage_stats,
        model_name=model_name,
        min_qids_for_new_card=min_qids_for_new_card,
    )
    write_skill_b(out_path, current_skill_md, result, frontmatter_override)
    if audit_json_path:
        os.makedirs(os.path.dirname(audit_json_path), exist_ok=True)
        with open(audit_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_number": batch_number,
                    "consolidation_summary": result.consolidation_summary,
                    "ops": result.ops,
                    "added_ids": result.added_ids,
                    "edited_ids": result.edited_ids,
                    "retired_ids": result.retired_ids,
                    "raw_reviser_response": result.raw,
                },
                f, ensure_ascii=False, indent=2,
            )
    if patch_log_path:
        import time as _time
        append_patch_log(patch_log_path, {
            "batch_number": batch_number,
            "created_at_iso": _time.strftime("%Y-%m-%dT%H:%M:%S"),
            "e_library_size_at_refresh": len(lib),
            "usage_stats_snapshot": dict(usage_stats),
            "consolidation_summary": result.consolidation_summary,
            "ops": result.ops,
            "added_ids": result.added_ids,
            "edited_ids": result.edited_ids,
            "retired_ids": result.retired_ids,
        })
    return result
