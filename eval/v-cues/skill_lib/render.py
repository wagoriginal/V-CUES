"""
SKILL.md v3 slicing.

No parsing, no dataclasses — the .md file is the source of truth. We
just read it as a string and cut out card sections on demand.

Card header shape:
    ### U-14 — statue_identity_location_verify
    ### T-01 — foo_bar_baz

A card body runs from its header to the next `### ` header (or EOF).

For actor-side injection (extract_cards), we additionally:
  - strip the ```yaml``` metadata fence (cluster_id / w / provenance /
    chain / pool_cap / origin / merged_variants — all mining artifacts
    with zero decision value for the actor)
  - strip italic trailers (*heterogeneous_note*, *evidence*, *provenance*)
  - normalize authoring tool names to runtime tool names:
      text_search → web_search
    (crop / layout_parsing stay as prose — they are describable actions
    the actor can execute via code_interpreter)

Mentor still reads the raw skill_md, so it can see provenance/evidence
when judging which cards to pick.
"""

import re
from typing import List, Optional


_CARD_ID_RE = re.compile(r"^U-\d+|^T-\d+")

_YAML_FENCE_RE = re.compile(r"^```yaml\n.*?^```\n?", re.MULTILINE | re.DOTALL)
_ITALIC_TRAILER_RE = re.compile(
    r"^\*(heterogeneous_note|evidence|provenance)\*:.*?(?=\n\n|\Z)",
    re.MULTILINE | re.DOTALL,
)

_TOOL_NAME_SUBS = [
    (re.compile(r"\btext_search\b"), "web_search"),
]


def read_skill_md(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_card(skill_md: str, card_id: str) -> Optional[str]:
    """Return the full card section text (header + body) or None."""
    if not _CARD_ID_RE.match(card_id):
        return None
    pattern = re.compile(
        rf"^### {re.escape(card_id)}\b.*?(?=^### |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    m = pattern.search(skill_md)
    return m.group(0).rstrip() if m else None


def _slim_card_body(text: str) -> str:
    text = _YAML_FENCE_RE.sub("", text)
    text = _ITALIC_TRAILER_RE.sub("", text)
    for pat, repl in _TOOL_NAME_SUBS:
        text = pat.sub(repl, text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_cards(
    skill_md: str, ids: List[str], slim: bool = True
) -> List[str]:
    """Preserve input order; skip ids that don't resolve.

    slim=True (default): actor-facing shape — yaml metadata fence and
    mining-artifact trailers dropped, tool names normalized to runtime.
    slim=False: raw card body verbatim (for debugging / mentor-side inspection).
    """
    out = []
    for cid in ids:
        text = extract_card(skill_md, cid)
        if text is None:
            continue
        if slim:
            text = _slim_card_body(text)
        out.append(text)
    return out


def list_card_ids(skill_md: str, kind: Optional[str] = None) -> List[str]:
    """Enumerate all card ids in the file. kind='U' or 'T' filters."""
    ids = re.findall(r"^### ([UT]-\d+)\b", skill_md, re.MULTILINE)
    if kind in ("U", "T"):
        ids = [i for i in ids if i.startswith(kind)]
    return ids


def render_actor_full_skill(skill_md: str) -> str:
    ids = list_card_ids(skill_md)
    cards = extract_cards(skill_md, ids, slim=True)
    return "\n\n".join(cards).strip()
