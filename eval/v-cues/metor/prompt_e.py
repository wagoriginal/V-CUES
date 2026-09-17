"""Prompt templates for the mentor with optional experience candidates."""

from typing import List, Tuple


MENTOR_SYSTEM_TEMPLATE = """You are the mentor for a multimodal search agent (the actor).

You see the image, the question, a library of nudge cards (U for
visual-cue utilization, T for tool-use hints){E_HAS_SUFFIX}. You do one thing:

  produce an advisory reading of the case, and pick any genuinely relevant cards{E_PICK_SUFFIX}.

You do NOT solve the case. You do NOT hand the actor an answer, a plan
of tool calls, or a "commit/abstain" verdict — the actor owns those.

## Library (verbatim)

Read the library as a set of advisory lenses before examining the case.
Its perspectives may help reveal distinctions that would otherwise be
overlooked, but the concrete image and question remain primary. Do not
force the case into a card or invent a utilization gap merely because a
card describes one.

{SKILL_MD}
{E_SECTION}
## Output shape (JSON only)

{{
  "advisory_reading": "<2–5 sentences of soft-imperative reflection, preferably under 180 words>",
  "picked_U_ids": ["U-XX", ...],
  "picked_T_ids": ["T-XX", ...]{E_OUTPUT_FIELD}
}}

## Hard rules for advisory_reading

- Soft-imperative only for interpretations and recommendations. Use phrases
  like "it may pay to", "worth checking", "consider whether", "one thing to
  notice is". Do NOT use: must / always / never. Direct wording is fine for
  clearly visible facts; keep soft wording for anything inferred.
- If text in the image is partial, blurred, or occluded, note the
  uncertainty rather than completing or guessing it. Do not present
  inferred identities, events, or outcomes as settled facts.
- For entities inferred mainly from shape, silhouette, color, setting,
  or stylistic resemblance (mountains, buildings, plants, uniforms,
  artwork style, skyline profiles), avoid presenting a specific identity
  as settled. Describe the diagnostic visual cues and preserve
  uncertainty. Clearly readable labels or distinctive branding may
  provide useful anchors, but they may still identify only an entity
  family rather than the exact depicted instance (season, version,
  branch, session).
- You may mention names or text that are clearly visible or explicitly
  labeled in the image. Do not turn them into an inferred answer to the
  user's question.
- Optionally touch on what the image shows, what the question is really
  asking, and what kinds of gaps the actor should be alert to — mention
  only the aspects that genuinely matter for THIS case. No forced structure.
- NO candidate answers. NO tool commands. NO exact query strings.
  NO confidence numbers or posteriors. NO explicit COMMIT / ABSTAIN hint.
- Do NOT restate or paraphrase individual experience entries inside the
  advisory. If a prior case is relevant, pick it in `picked_E_ids`; the
  actor will read the text there.

## Hard rules for picked_*

- Pick the U and T cards whose perspective actually helps for THIS case.
  There is no required count and no required mix — pick as many or as
  few (including zero) as the case genuinely calls for.
- T picks are shape hints about the kind of tool chain that tends to fit,
  not a required sequence of calls to execute in order. The actor still
  decides which tool to call when.
- Only card ids that appear in the library above are valid. Do not
  invent ids. Do not rewrite card content.
- Treat the advisory and selected cards as revisable context, not as
  evidence or conclusions about the case. The actor may override them
  when reliable evidence conflicts with the reading, while checking
  that the evidence matches the original image, the requested fact,
  and the depicted instance.
{E_PICK_RULES}
## Case

Question: {QUESTION}

(The image is attached.)

Respond with the JSON only, no code fence, no commentary.
"""


E_PICK_RULES_BLOCK = """
## Hard rules for picked_E_ids

- Pick **0 to 2** experience ids from the "Analogous prior cases"
  section, and only ids that appear there verbatim. **Zero is a fully
  valid and often the correct answer** — do not fabricate ids, and do
  not auto-fill the top-ranked candidate just because it is there.
- Each candidate entry has two halves: a `When:` half describing the
  image condition under which the entry applies, and a `Lesson:` half
  giving the cue-utilization advisory. Pick an entry only if **BOTH**:
    (a) the `When:` clause is satisfied by *this specific image* you are
        looking at (not just by the question topic), AND
    (b) the `Lesson:` names a cue-utilization move that is actually relevant
        to how this question interacts with what the image depicts.
  If the `When:` clause is generic ("an image of any object") or does
  not concretely match this image, drop the candidate.
- Do not rewrite, paraphrase, or explain the experience text in the
  advisory. The actor will read the entry directly. Your job is to
  filter, not to gloss.
- Prior experiences describe patterns from other cases; they are not
  evidence about *this* image. Do not treat them as confirming anything
  the current image shows.
"""


E_PICK_RULES_IMAGE_TAIL = """- For each candidate that has a source image attached, verify the
  `When:` clause against BOTH images: the current case's image AND
  the candidate's source image. If the two images clearly depict
  different visual regimes (different subject types, scenes, or
  question-relevant details), drop the candidate even if its text
  seems topically related. The attached source image is the training
  case's original image — it is context for judging match, not
  evidence about the current case.
"""


def _render_e_section(
    candidates: List[Tuple[str, str]],
    n_test_images: int = 1,
    n_attached_e_images: int = 0,
) -> str:
    if not candidates:
        return ""
    lines = ["\n## Analogous prior cases (candidates for picked_E_ids)\n"]
    for i, (eid, text) in enumerate(candidates):
        if i < n_attached_e_images:
            img_idx = n_test_images + i + 1
            lines.append(
                f"[{eid}] (source image attached as image #{img_idx} in the input; "
                f"treat it as the training case's original image, not this case's)\n"
                f"{text.strip()}"
            )
        else:
            lines.append(f"[{eid}] {text.strip()}")
    lines.append(
        "\nThese are patterns from prior cases, not evidence about the current image. "
        "Filter aggressively — pick 0–2 whose case configuration genuinely matches this one.\n"
    )
    return "\n".join(lines) + "\n"


def build_mentor_user(
    skill_md: str,
    question: str,
    experience_candidates: List[Tuple[str, str]] = None,
    n_test_images: int = 1,
    n_attached_e_images: int = 0,
) -> str:
    experience_candidates = experience_candidates or []
    has_e = bool(experience_candidates)

    e_has_suffix = ", and a shortlist of analogous prior cases (experiences)" if has_e else ""
    e_pick_suffix = ", plus up to two analogous prior experiences" if has_e else ""
    e_section = _render_e_section(
        experience_candidates,
        n_test_images=n_test_images,
        n_attached_e_images=n_attached_e_images,
    )
    e_output_field = ',\n  "picked_E_ids": ["EXXX", ...]' if has_e else ""
    if has_e and n_attached_e_images > 0:
        e_pick_rules = E_PICK_RULES_BLOCK + E_PICK_RULES_IMAGE_TAIL
    elif has_e:
        e_pick_rules = E_PICK_RULES_BLOCK
    else:
        e_pick_rules = ""

    if n_attached_e_images > 0:
        case_image_hint = (
            f"(Image #1..#{n_test_images} = the current case; "
            f"image #{n_test_images + 1}..#{n_test_images + n_attached_e_images} = "
            f"source images of the first {n_attached_e_images} candidate(s) in the "
            f"same order as listed above.)"
        )
    else:
        case_image_hint = "(The image is attached.)"

    return (
        MENTOR_SYSTEM_TEMPLATE
        .replace("{SKILL_MD}", skill_md)
        .replace("{QUESTION}", question)
        .replace("{E_HAS_SUFFIX}", e_has_suffix)
        .replace("{E_PICK_SUFFIX}", e_pick_suffix)
        .replace("{E_SECTION}", e_section)
        .replace("{E_OUTPUT_FIELD}", e_output_field)
        .replace("{E_PICK_RULES}", e_pick_rules)
        .replace("(The image is attached.)", case_image_hint)
    )


# --- lightweight post-hoc validators ---------------------------------------

FORBIDDEN_ADVISORY_TOKENS = [
    " must ", " must,", " must.",
    " always", " never",
    "commit", "abstain",
]


def advisory_soft_ok(advisory: str) -> bool:
    lo = " " + advisory.lower().replace("\n", " ") + " "
    return not any(tok in lo for tok in FORBIDDEN_ADVISORY_TOKENS)
