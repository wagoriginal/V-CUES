"""Stage 2.5 — per-cluster VLM visual coherence sanity check.

Reads stage2_outputs/u_clusters.jsonl and, for each cluster, sends a small image
sample + aggregated VFP/KGAP text to a VLM. The VLM decides whether the images
share a coherent visual/situational pattern that can back a single soft nudge,
or whether the cluster should be split / dropped.

Output: stage2p5_outputs/u_clusters_reviewed.jsonl (one record per original
cluster, tagged with coherent / cluster_title / subgroups / needs_review /
vlm_raw). No cluster is deleted here — Stage 3 phrasing decides what to keep.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
STAGE2_OUT = ROOT_DIR / "stage2_outputs" / "u_clusters.jsonl"
OUT_DIR = ROOT_DIR / "stage2p5_outputs"
OUT_DIR.mkdir(exist_ok=True)
OUT_FILE = OUT_DIR / "u_clusters_reviewed.jsonl"
LOG_FILE = OUT_DIR / "run.log"

BASE_URL = os.environ.get("REASONING_END_POINT") or "https://api.openai.com/v1"
MODEL = os.environ.get("REASONING_MODEL_NAME") or "gpt-4o-mini"
API_KEY = os.environ.get("REASONING_API_KEY") or os.environ.get("EXPERIENCE_API_KEY")

MAX_TOKENS = 4000
REQ_TIMEOUT = 240
MAX_RETRIES = 6

SYSTEM_PROMPT = (
    "You are reviewing an automatically formed cluster of multimodal "
    "search-agent trajectories. The cluster was formed by grouping trajectories "
    "whose planning text—what the agent noticed in the image, what the question "
    "required, and what remained uncertain—was similar. You see a small set of "
    "representative samples together with their aligned questions and trajectory "
    "summaries.\n\n"

    "Your job is to sanity-check the CLUSTER BOUNDARY, not to author the final "
    "skill card and not to judge visual template similarity. Treat every sample "
    "as an aligned (image, question) case. The same image content may imply "
    "different cue-utilization situations under different questions, while "
    "visually different subjects may belong together when the questions make "
    "the same visual-cue role relevant.\n\n"

    "Judge whether the samples share the SAME reusable VISUAL-CUE UTILIZATION "
    "RELATION: a recurring pattern in which specific visible information plays "
    "a similar task role across cases — that is, the visual cues serve a similar "
    "function in supporting subsequent information acquisition or evidence "
    "verification. Examples include: a displayed participant name identifies "
    "contestants but does not establish an outcome; readable text in an image "
    "may serve as a direct answer, a disambiguation breadcrumb, or an unreliable "
    "partial cue; a recognizable entity family still requires instance-level "
    "disambiguation (year, edition, branch, match); a displayed current state "
    "does not establish a requested final outcome; a small localized cue carries "
    "the key signal while the full-frame view only provides context.\n\n"

    "A cluster is NOT coherent merely because all cases contain unfamiliar "
    "entities, require external retrieval, could benefit from verification, "
    "could use the same tool, or depict visually similar subjects. The shared "
    "relation should describe a specific way in which visual cues bear on the "
    "question — what role the cues play, what they can or cannot establish, "
    "and what misinterpretation risk they share.\n\n"

    "Diverse visual subjects with the same cue-utilization relation are "
    "coherent. Similar visual subjects whose cues play different task roles "
    "under their respective questions are incoherent.\n\n"

    "Return strict JSON only. Schema: "
    '{"coherent": bool, "cluster_title": str, "trigger_summary": str, '
    '"reasoning": str, "subgroups": [{"title": str, "trigger": str, '
    '"image_indices": [int]}] or []}. '
    "cluster_title: 5-15 words naming the shared visual-cue utilization pattern. "
    "trigger_summary: one short sentence describing the shared cue-utilization "
    "relation (what visual information is relevant, what task role it plays, "
    "and what boundary it has); do not prescribe a tool sequence. "
    "reasoning: briefly identify which samples support the relation and explain "
    "why it is more specific than generic retrieval, verification, or tool "
    "advice. "
    "If coherent=true, subgroups must be []. If coherent=false, list 2-3 "
    "subgroups by 0-based image_indices distinguished by different "
    "cue-utilization relations; leftovers may be dropped. "
    "No prose outside JSON and no markdown."
)


def load_image_as_data_url(path: str) -> str:
    p = Path(path)
    ext = p.suffix.lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp"}.get(ext, "jpeg")
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:image/{mime};base64,{b64}"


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


def call_vlm(user_content):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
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
                content = msg.get("content") or ""
                usage = result.get("usage") or {}
                return content, usage, None
        except urllib.error.HTTPError as e:
            body_err = e.read().decode(errors="replace")[:400]
            if e.code in (408, 429, 500, 502, 503, 504):
                sleep = min(45, 2 ** attempt)
                log(f"HTTP {e.code} attempt {attempt}, sleep {sleep}s: {body_err[:120]}")
                time.sleep(sleep)
                continue
            return "", {}, f"HTTP {e.code}: {body_err}"
        except Exception as e:
            sleep = min(30, 2 ** attempt)
            log(f"{type(e).__name__} attempt {attempt}, sleep {sleep}s: {e}")
            time.sleep(sleep)
    return "", {}, "max_retries_exceeded"


def _header_text(cluster: dict, n_centroid: int, n_periphery: int) -> str:
    lines = [f"Cluster id: {cluster.get('cluster_id')}",
             f"cluster_size: {cluster.get('size')}"]
    dd = cluster.get("domain_distribution") or {}
    lines.append(
        "domain_distribution: "
        + ", ".join(f"{k}={v}" for k, v in sorted(dd.items(), key=lambda kv: -kv[1]))
    )
    lines.append("")
    lines.append(
        f"Below are {n_centroid} aligned (image, question, VFP, KGAP) exemplars "
        "closest to the cluster centroid (most typical), followed by "
        f"{n_periphery} periphery images without paired text — use the aligned "
        "samples to identify the candidate image–question trigger, then check "
        "whether the periphery images plausibly instantiate the same trigger."
    )
    avoids = cluster.get("avoid_candidates", [])[:5]
    if avoids:
        lines.append("")
        lines.append("Recurring 'knowledge-gap' negative statements from the cluster (up to 5):")
        for a in avoids:
            a = a.strip().replace("\n", " ")
            if len(a) > 260:
                a = a[:260] + "…"
            lines.append(f"  - {a}")
    lines.append("")
    lines.append("Decide coherence and title as instructed in the system message.")
    return "\n".join(lines)


def build_user_content(
    cluster: dict,
    exemplar_records: list,
    periphery_paths: list,
    exemplar_char_cap: int = 500,
):
    """Per-sample aligned blocks: each aligned exemplar contributes a text card
    (Sample i: question / VFP / KGAP) immediately followed by its image.
    Periphery images (no paired text) are appended at the end under a divider.
    """
    n_centroid = len(exemplar_records)
    n_periphery = len(periphery_paths)
    content = [{"type": "text", "text": _header_text(cluster, n_centroid, n_periphery)}]

    for i, ex in enumerate(exemplar_records):
        q = (ex.get("question") or "").strip().replace("\n", " ")
        vfp = (ex.get("vfp") or "").strip().replace("\n", " ")
        kgap = (ex.get("kgap") or "").strip().replace("\n", " ")
        if len(vfp) > exemplar_char_cap:
            vfp = vfp[:exemplar_char_cap] + "…"
        if len(kgap) > exemplar_char_cap:
            kgap = kgap[:exemplar_char_cap] + "…"
        block = (
            f"Sample {i} [centroid]\n"
            f"Question: {q[:220]}\n"
            f"VFP: {vfp}\n"
            f"KGAP: {kgap}\n"
            f"(image #{i} — next attachment)"
        )
        content.append({"type": "text", "text": block})
        try:
            content.append({
                "type": "image_url",
                "image_url": {"url": load_image_as_data_url(ex["image_path"])},
            })
        except Exception as e:
            log(f"  image_load_fail(sample {i}) {ex.get('image_path')}: {e}")

    if periphery_paths:
        content.append({
            "type": "text",
            "text": (
                f"--- Periphery images {n_centroid}..{n_centroid + n_periphery - 1} "
                "(no paired text): random samples from elsewhere in the cluster. "
                "Check whether the trigger inferred from the aligned samples above "
                "plausibly holds for these too."
            ),
        })
        for j, pth in enumerate(periphery_paths):
            idx = n_centroid + j
            content.append({"type": "text", "text": f"Sample {idx} [periphery] (image only)"})
            try:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": load_image_as_data_url(pth)},
                })
            except Exception as e:
                log(f"  image_load_fail(periphery {idx}) {pth}: {e}")
    return content


def process_cluster(cluster: dict, max_images: int, centroid_first: int = 5) -> dict:
    cid = cluster.get("cluster_id")
    # Aligned exemplars: text (Q/VFP/KGAP) + image. Cap at centroid_first.
    exemplar_records = [
        ex for ex in cluster.get("exemplars", [])[:centroid_first]
        if ex.get("image_path") and Path(ex["image_path"]).exists()
    ]
    ex_paths = {ex["image_path"] for ex in exemplar_records}
    # Periphery: images only, no paired text (stage2 does not carry per-image Q/VFP).
    peri_paths_all = [
        p for p in (cluster.get("image_sample_paths") or [])
        if p and Path(p).exists() and p not in ex_paths
    ]
    n_peri = max(0, max_images - len(exemplar_records))
    peri_paths = peri_paths_all[:n_peri]
    all_paths = [ex["image_path"] for ex in exemplar_records] + peri_paths
    if not all_paths:
        return {
            "cluster_id": cid,
            "size": cluster.get("size"),
            "coherent": None,
            "needs_review": True,
            "error": "no_images_available",
            "vlm_raw": None,
        }
    user_content = build_user_content(cluster, exemplar_records, peri_paths)
    paths = all_paths  # kept for the "image_sample_paths_used" trace
    content, usage, err = call_vlm(user_content)
    if err:
        log(f"[c{cid}] vlm_error: {err[:200]}")
        return {
            "cluster_id": cid,
            "size": cluster.get("size"),
            "coherent": None,
            "needs_review": True,
            "error": err,
            "vlm_raw": content,
        }
    parsed, status = parse_json(content)
    coherent = None
    title = None
    subgroups = []
    reasoning = None
    if parsed and isinstance(parsed, dict):
        coherent = parsed.get("coherent")
        title = parsed.get("cluster_title")
        subgroups = parsed.get("subgroups") or []
        reasoning = parsed.get("reasoning")
    trigger = parsed.get("trigger_summary") if isinstance(parsed, dict) else None
    return {
        "cluster_id": cid,
        "size": cluster.get("size"),
        "n_images_shown": len(paths),
        "image_sample_paths_used": paths,
        "coherent": coherent,
        "cluster_title": title,
        "trigger_summary": trigger,
        "reasoning": reasoning,
        "subgroups": subgroups,
        "needs_review": (coherent is None),
        "parse_status": status,
        "usage": usage,
        "vlm_raw": None if coherent is not None else content[:2000],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=str(STAGE2_OUT))
    parser.add_argument("--out", default=str(OUT_FILE))
    parser.add_argument("--max-images", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="0=all")
    parser.add_argument("--only-cluster", type=int, default=None,
                        help="Debug: process a single cluster_id and print result to stdout")
    args = parser.parse_args()

    if not API_KEY:
        print("[stage2.5] missing REASONING_API_KEY / EXPERIENCE_API_KEY", file=sys.stderr)
        return 2

    with open(args.inp) as f:
        clusters = [json.loads(l) for l in f if l.strip()]
    if args.only_cluster is not None:
        clusters = [c for c in clusters if c.get("cluster_id") == args.only_cluster]
        if not clusters:
            print(f"[stage2.5] cluster_id={args.only_cluster} not found", file=sys.stderr)
            return 2
    if args.limit:
        clusters = clusters[: args.limit]

    LOG_FILE.write_text("")
    log(f"[stage2.5] {len(clusters)} clusters, model={MODEL}, workers={args.workers}")

    results: list = [None] * len(clusters)
    start = time.time()

    def _run(idx_cluster):
        idx, cluster = idx_cluster
        try:
            r = process_cluster(cluster, args.max_images)
        except Exception as e:
            r = {
                "cluster_id": cluster.get("cluster_id"),
                "size": cluster.get("size"),
                "coherent": None,
                "needs_review": True,
                "error": f"exception:{type(e).__name__}:{e}",
            }
        results[idx] = r
        c = r.get("coherent")
        marker = "✓" if c is True else ("⚠" if c is False else "?")
        log(
            f"  [c{r.get('cluster_id'):>2}] {marker} title={(r.get('cluster_title') or '')[:60]!r} "
            f"subgroups={len(r.get('subgroups') or [])} err={r.get('error') is not None}"
        )

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_run, list(enumerate(clusters))))

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_coh = sum(1 for r in results if r.get("coherent") is True)
    n_incoh = sum(1 for r in results if r.get("coherent") is False)
    n_bad = sum(1 for r in results if r.get("coherent") is None)
    dt = time.time() - start
    log(
        f"[stage2.5] done in {dt:.1f}s -> {args.out} | "
        f"coherent={n_coh} incoherent={n_incoh} needs_review={n_bad}"
    )
    if args.only_cluster is not None:
        print(json.dumps(results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
