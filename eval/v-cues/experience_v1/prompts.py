"""Prompt templates for mining benchmark-local experience entries."""


ROLLOUT_SUMMARY_PROMPT = """You are analyzing one rollout of a multimodal search agent on a benchmark question. Your job is to observe how the agent *utilized visual cues from the image to drive its search*, not to score its tool use. Ground truth is provided so you can locate the exact cue-utilization step that failed or succeeded — do NOT reveal or copy the answer in your summary.

## Case

Question:
{QUESTION}

Ground truth answer (for your reference only, DO NOT copy):
{GROUND_TRUTH}

Rollout trajectory (turn-by-turn):
{TRAJECTORY}

Final answer the agent gave:
{FINAL_ANSWER}

Judge verdict on this rollout: {VERDICT}

## Task

Write a short, structured observation covering the eight items below. Focus on *visual-cue utilization*: how the agent selected, interpreted, and operationalized visual information from the image to drive its search, and how that utilization held up (or failed) as evidence came in. Each item = 1–2 sentences. Skip an item only if the trajectory genuinely offers no information about it (say "N/A" — do not fabricate).

1. **question_referent** — What object / region / information carrier in the image did the agent bind the question to at turn 0? Did that binding match what the question is actually asking about?
2. **requested_fact** — Did the agent keep the *final requested fact* (the specific attribute the question wants) visible throughout, or did it drift to a related-but-different fact?
3. **visual_cue_to_query** — Which visible cues (text, shape, layout, color, setting) did the agent lift into search queries? Which diagnostic cues were left on the table?
4. **instance_specificity** — Did the agent distinguish the specific depicted instance (this season / this match / this branch / this session) from the broader family, or collapse them?
5. **evidence_reshapes_reading** — When retrieval results came in, did they cause the agent to revise its interpretation of the image, or did the agent stay locked on the original reading?
6. **evidence_role** — For the *decisive* piece of evidence (the one behind the final answer), was it treated as a clue, corroborative evidence, or a direct answer? Was that role warranted?
7. **skill_influence** — If a mentor advisory or nudge cards were injected (see system prompt content in trajectory context), how did they visibly shape (or fail to shape) the cue-utilization path? "N/A" if none.
8. **failure_side** — If the rollout got the wrong answer, was the miss primarily on the cue-utilization side (item 1–6), or was cue utilization fine and the failure came from execution / retrieval quality / an obscure fact? Say "success" if the answer was correct.

## Output shape (JSON only, no commentary)

{{
  "question_referent": "...",
  "requested_fact": "...",
  "visual_cue_to_query": "...",
  "instance_specificity": "...",
  "evidence_reshapes_reading": "...",
  "evidence_role": "...",
  "skill_influence": "...",
  "failure_side": "..."
}}
"""


INTRA_CRITIQUE_PROMPT = """You are extracting *reusable visual-cue utilization lessons* from one benchmark case (image + question + rollouts). A cue-utilization lesson has two inseparable parts:

  1. `visual_case_cue`: a language description of the image condition that
     makes this lesson applicable. It must be concrete enough that a
     downstream mentor, looking at a *different* image, could decide
     whether the same condition holds. Do NOT name specific entities
     from the current image — describe visible properties instead
     (e.g. "a photograph of a rectangular commemorative plaque with
     multi-line engraved text", not "the plaque for John Smith").

  2. `lesson`: the visual-cue utilization heuristic itself — a soft
     advisory about how to select, interpret, or operationalize the
     image's visual information for search, and what failure mode to be
     alert to. Do NOT tell the agent which tool to call, or in what order.

## Case

Question:
{QUESTION}

Ground truth (for your reference only, DO NOT copy into the lesson):
{GROUND_TRUTH}

Per-rollout cue-utilization observations (from the previous stage):
{ROLLOUT_SUMMARIES}

## Extraction rules (hard)

1. **Zero or more lessons is fine**. Output an empty list if the case does not yield a reusable pattern. Not every failure teaches a cue-utilization lesson — some are pure execution slips, obscure facts, or label noise.
2. **`visual_case_cue` is required and non-empty**. If you cannot describe a repeatable image condition without naming this image's specific entities, the lesson is not reusable — drop it. "The image shows something" is not a valid cue.
3. **Reject generic advice**. Lessons whose entire content reduces to "verify externally", "search more", "cross-check sources", "be careful with dates", "don't rely on memory", "prefer official sources" are BANNED. If that is the only lesson you can extract, output no lessons.
4. **Never copy** the ground-truth answer, proper nouns from the image, exact search queries the agent used, or the benchmark id, in either `visual_case_cue` or `lesson`.
5. **Not a fix recipe**. Do not write "the correct move was to search X" — write the observation that would have made a next-time agent slow down or read the image differently.
6. **No forced category tags**. Do not force the lesson into referent / carrier / evidence buckets; describe the mechanism plainly.
7. **≤32 words for `visual_case_cue`, ≤64 words for `lesson`.** Use the soft template `When [case configuration], consider [cue-utilization lesson], because [brief consequence/boundary].` as a guide for `lesson`, not a schema.
8. Include boundary conditions inline (e.g. "unless there is a clearly readable version/date label"). Do not invent them if the case doesn't demonstrate one.
9. It is valid to extract a lesson from a *successful* rollout too — a positive move that would have failed under a small perturbation is worth naming.

## Output shape (JSON only)

{{
  "lessons": [
    {{
      "visual_case_cue": "<image condition, ≤32 words, no specific entity names>",
      "lesson": "<cue-utilization lesson, ≤64 words, soft advisory>",
      "supports": ["<'rollout_0' | 'rollout_1' | 'both'>"],
      "analysis_tags": ["<optional free-form tag(s)>, may be empty"]
    }}
  ]
}}

If the case yields no reusable cue-utilization lesson, return {{"lessons": []}}.
"""


REFINE_PROMPT = """You are curating a benchmark-local Experience library. You will see a list of candidate visual-cue utilization lessons drawn from multiple cases; each candidate has a `visual_case_cue` and a `lesson`. Consolidate them into a compact, non-redundant set.

## Candidate lessons

{CANDIDATES}

## Refine rules

1. **Merge** near-duplicate lessons: if two candidates share BOTH a similar `visual_case_cue` AND a similar `lesson`, produce a single merged entry. Preserve the union of their `supports` and `analysis_tags`, and keep the most concrete cue phrasing.
2. **Do not merge** two lessons that share only the `lesson` half but differ in `visual_case_cue` — they are separate multimodal experiences.
3. **Drop** lessons that are: (a) reducible to "verify externally / search more / don't rely on memory" style generic advice, (b) too specific to be reusable (single-instance recipe), (c) implicitly contain the answer, (d) have an empty or vacuous `visual_case_cue`.
4. **Keep both** positive lessons (successful moves) and negative lessons (failure patterns) if they are non-redundant.
5. **Preserve boundary conditions** inline — do not strip "unless…" or "when…" clauses during merge.
6. **Do not invent** new lessons or cues not present in the candidates.
7. Preserve the ≤32-word cap on `visual_case_cue` and ≤64-word cap on `lesson`.

## Output shape (JSON only)

{{
  "kept": [
    {{
      "visual_case_cue": "<merged / kept cue>",
      "lesson": "<merged / kept lesson>",
      "supports": ["<union of original supports>"],
      "analysis_tags": ["..."],
      "derived_from": ["<candidate_id(s) from input>"]
    }}
  ],
  "dropped": [
    {{"candidate_id": "<id>", "reason": "<one short line>"}}
  ]
}}
"""