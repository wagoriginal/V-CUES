"""
Actor system-prompt composition.

Three arm shapes:
    noskill              — pass base prompt through untouched
    full_skill_no_mentor — inject the full SKILL.md library
    mentor               — inject mentor advisory + picked U/T cards only

The composed string is set into `args._sample_system_prompt` and read by
eval/engine/api_processors.py inside the XSkill-derived tool loop.
"""

import os
from typing import List, Optional

from ..skill_lib.render import render_actor_full_skill

PREAMBLE_MENTOR = """Below, the mentor has
looked at the same image and question and left you an advisory reading
plus a small set of nudge cards it thinks are relevant. This material is
perspective, not directive:

- The mentor's advisory reading and picked cards are suggestions to
  consider — not commands. When your tool observations conflict with the
  mentor's reading, trust the observations.
- The cards describe soft heuristics ("when...", "consider...", "avoid...").
  They do not tell you exactly which tool to call or what to answer.
- You still decide when to search, when to visit, when to answer.
"""

PREAMBLE_MENTOR_GUIDANCE_ONLY = """The guidance for the task is provided as follows:"""

PREAMBLE_FULL = """Below is a nudge cardlibrary distilled from prior search trajectories. Treat the
cards as perspective, not commands. They describe soft heuristics
("when...", "consider...", "avoid..."). They do not tell you exactly
which tool to call or what to answer.
"""


def compose(
    base_system_prompt: str,
    skill_md: Optional[str] = None,
    advisory: str = "",
    picked_U_texts: Optional[List[str]] = None,
    picked_T_texts: Optional[List[str]] = None,
    picked_E_texts: Optional[List[str]] = None,
) -> str:
    """
    Arm dispatch by argument shape:

    - both `skill_md` and picks are None/empty and `advisory` is empty
      → noskill (returns base_system_prompt unchanged).
    - `skill_md` is provided AND picks are all empty
      → full_skill_no_mentor (dump SKILL.md verbatim + base).
    - `advisory` or picks are provided
      → mentor arm (advisory + picked cards + base). `skill_md` is
        ignored in this branch.
    - `picked_E_texts` is the E v1 extension: analogous prior cases
      spliced in as advisory analogies. Section is emitted only when
      non-empty; when empty, the composed prompt is byte-equivalent to
      the mentor arm without E.
    """
    picked_U_texts = picked_U_texts or []
    picked_T_texts = picked_T_texts or []
    picked_E_texts = picked_E_texts or []
    has_mentor_out = (
        bool(advisory) or bool(picked_U_texts) or bool(picked_T_texts) or bool(picked_E_texts)
    )

    if has_mentor_out:
        mentor_preamble = PREAMBLE_MENTOR_GUIDANCE_ONLY if os.environ.get("PRISM_MENTOR_PREAMBLE_VARIANT") == "guidance_only" else PREAMBLE_MENTOR
        parts = [mentor_preamble.strip()]
        if advisory:
            parts.append("## Mentor advisory reading\n\n" + advisory.strip())
        if picked_U_texts:
            parts.append(
                "## Visual-cue utilization patterns to keep in mind\n\n"
                + "\n\n".join(t.strip() for t in picked_U_texts)
            )
        if picked_T_texts:
            parts.append(
                "## Tool-use hints to keep in mind\n\n"
                + "\n\n".join(t.strip() for t in picked_T_texts)
            )
        if picked_E_texts:
            e_block = "\n\n".join(t.strip() for t in picked_E_texts)
            parts.append(
                "## Analogous prior experiences\n\n"
                + e_block
                + "\n\nThese are analogies from prior cases, not evidence about the "
                  "current image. Do not copy their entities, answers, exact queries, "
                  "or tool order unless independently supported here."
            )
        parts.append("---")
        parts.append(base_system_prompt.strip())
        return "\n\n".join(parts)

    if skill_md:
        actor_skill_md = render_actor_full_skill(skill_md)
        return (
            PREAMBLE_FULL.strip()
            + "\n\n"
            + actor_skill_md
            + "\n\n---\n\n"
            + base_system_prompt.strip()
        )

    return base_system_prompt
