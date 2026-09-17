"""Stage 2 v2: T frequency mining + U dual-channel embedding + clustering.

Reads   stage1_outputs/records.jsonl (v2 schema, 3500 records)
Writes  stage2_outputs/t_candidates.jsonl
        stage2_outputs/u_clusters.jsonl
        stage2_outputs/u_embeddings_<model>_v2.npy (cache)

Changes vs v1 stage2_mine.py:
- U-side text now includes both the plan channel (vfp + kgap) AND the
  execution channel (per-turn reasoning + result_summary + final_reasoning),
  so clusters can distinguish "same plan-time framing, different execution
  outcome" cases.
- T-side mining adds ARG-enriched chains — image_search that follows a
  crop step is counted differently from bare image_search, and text_search
  refined queries are counted differently from first-shot ones. Bare-name
  chains are still produced for the coarse T slots.
- Clustering respects the original plan: HDBSCAN parameter grid + agglomerative
  distance threshold sweep, no KMeans. Nothing is auto-committed; run with
  --commit <config> to write u_clusters.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests

STAGE1_PATH = Path(__file__).parent / "stage1_outputs" / "records.jsonl"
OUT_DIR = Path(__file__).parent / "stage2_outputs"
T_PATH = OUT_DIR / "t_candidates.jsonl"
U_PATH = OUT_DIR / "u_clusters.jsonl"

KGAP_NEG_RE = re.compile(
    r"([^.\n]*?\b("
    r"should not|shouldn't|cannot|can[’']?t|do not|don[’']?t|"
    r"must not|mustn[’']?t|"
    r"may be (outdated|incomplete|misleading|stale|unreliable)|"
    r"could confuse|often confused|easy to confuse|"
    r"insufficient|not enough|not sufficient|risk of|"
    r"unreliable|misleading"
    r")\b[^.\n]*\.)",
    re.IGNORECASE,
)


def load_records() -> list[dict[str, Any]]:
    return [json.loads(l) for l in STAGE1_PATH.open()]


# ------------------------------ T mining ------------------------------

def _tool_pre_step(tool_calls_this_turn: list[dict[str, Any]],
                   prev_calls: list[list[dict[str, Any]]]) -> str:
    """Return a tag if this turn's tool is preceded by a modifier tool."""
    if not tool_calls_this_turn:
        return ""
    tag = ""
    # look at the immediately preceding turn's last tool
    if prev_calls:
        last_prev = prev_calls[-1][-1]["name"] if prev_calls[-1] else ""
        if last_prev in ("crop", "layout_parsing", "sharpen", "super_resolution"):
            tag = last_prev
    return tag


def enrich_chain(trace: list[dict[str, Any]]) -> list[str]:
    """Turn execution_trace into a chain string with arg-derived qualifiers.

    - image_search after crop → "image_search[after_crop]"
    - text_search after another text_search with a different q → "text_search[refined]"
    - super_resolution/sharpen/layout_parsing are kept as their own steps
    """
    chain: list[str] = []
    prev_text_q: str | None = None
    prev_tool: str | None = None
    for t in trace:
        for tc in t.get("tool_calls", []):
            name = tc.get("name") or ""
            args_sum = tc.get("args_summary") or ""
            token = name
            if name == "image_search" and prev_tool == "crop":
                token = "image_search[after_crop]"
            elif name in ("text_search", "web_search"):
                # extract q string for refinement detection
                m = re.search(r'q="([^"]*)"', args_sum)
                q_now = m.group(1).lower().strip() if m else ""
                if prev_text_q is not None and q_now and q_now != prev_text_q:
                    token = f"{name}[refined]"
                prev_text_q = q_now
            chain.append(token)
            prev_tool = name
    return chain


def mine_t(recs: list[dict[str, Any]], top_n: int = 8) -> list[dict[str, Any]]:
    bare_counter: Counter[str] = Counter()
    enriched_counter: Counter[str] = Counter()
    bare_examples: dict[str, list[str]] = defaultdict(list)
    enriched_examples: dict[str, list[str]] = defaultdict(list)
    bare_domains: dict[str, Counter[str]] = defaultdict(Counter)
    enriched_domains: dict[str, Counter[str]] = defaultdict(Counter)

    for r in recs:
        bare_chain = " -> ".join(r.get("tool_call_sequence") or [])
        if bare_chain:
            bare_counter[bare_chain] += 1
            if len(bare_examples[bare_chain]) < 5:
                bare_examples[bare_chain].append(r["record_id"])
            bare_domains[bare_chain][r["domain"]] += 1
        enriched = enrich_chain(r.get("execution_trace") or [])
        enriched_str = " -> ".join(enriched)
        if enriched_str:
            enriched_counter[enriched_str] += 1
            if len(enriched_examples[enriched_str]) < 5:
                enriched_examples[enriched_str].append(r["record_id"])
            enriched_domains[enriched_str][r["domain"]] += 1

    bare_total = sum(bare_counter.values())
    enr_total = sum(enriched_counter.values())
    out: list[dict[str, Any]] = []
    for chain, cnt in bare_counter.most_common(top_n):
        out.append({
            "kind": "bare_chain",
            "chain": chain,
            "steps": chain.split(" -> "),
            "w": cnt,
            "share": round(cnt / bare_total, 4) if bare_total else 0.0,
            "domain_distribution": dict(bare_domains[chain]),
            "example_records": bare_examples[chain],
        })
    for chain, cnt in enriched_counter.most_common(top_n):
        out.append({
            "kind": "enriched_chain",
            "chain": chain,
            "steps": chain.split(" -> "),
            "w": cnt,
            "share": round(cnt / enr_total, 4) if enr_total else 0.0,
            "domain_distribution": dict(enriched_domains[chain]),
            "example_records": enriched_examples[chain],
        })
    return out


# ------------------------------ U mining ------------------------------

def build_u_text(r: dict[str, Any], max_chars: int = 2400) -> str:
    """Build the joint plan + execution text for embedding.

    Format:
        VFP: <vfp>
        KGAP: <kgap>
        EXEC:
          T1: <reasoning[:200]> | tools=[names] | obs=<result_summary[:200]>
          T2: ...
        FINAL: <final_reasoning[:200]> => <final_answer>
    """
    vfp = (r.get("vfp") or "").strip()
    kgap = (r.get("kgap") or "").strip()
    parts = [f"VFP: {vfp}", f"KGAP: {kgap}"]
    trace = r.get("execution_trace") or []
    if trace:
        parts.append("EXEC:")
        for t in trace:
            reasoning = (t.get("reasoning") or "").strip()[:200]
            tools = ",".join(tc.get("name", "") for tc in t.get("tool_calls", []))
            obs = (t.get("result_summary") or "").strip()[:200]
            parts.append(f"  T{t['turn']}: {reasoning} | tools=[{tools}] | obs={obs}")
    fin_r = (r.get("final_reasoning") or "").strip()[:200]
    fin_a = (r.get("final_answer") or "").strip()[:80]
    parts.append(f"FINAL: {fin_r} => {fin_a}")
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def embed_texts(texts: list[str], model_name: str = "text-embedding-3-small",
                batch_size: int = 32, workers: int = 8,
                cache_path: Path | None = None) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        embs = np.load(cache_path)
        if embs.shape[0] == len(texts):
            print(f"[stage2] loaded cached embeddings <- {cache_path}", flush=True)
            return embs.astype(np.float32)
        print(f"[stage2] cache size mismatch ({embs.shape[0]} vs {len(texts)}); "
              f"re-embedding", flush=True)

    api_key = os.environ.get("EXPERIENCE_EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY")
    endpoint = (
        os.environ.get("EXPERIENCE_EMBEDDING_ENDPOINT")
        or os.environ.get("OPENAI_API_BASE")
        or "https://api.openai.com/v1"
    )
    if not api_key:
        raise RuntimeError("EXPERIENCE_EMBEDDING_API_KEY not set")
    endpoint = endpoint.rstrip("/")
    if "/v1" not in endpoint:
        endpoint = endpoint + "/v1"
    url = f"{endpoint}/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    from requests.adapters import HTTPAdapter
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=max(workers, 4),
                          pool_maxsize=max(workers * 2, 8))
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    n = len(texts)
    result: list[np.ndarray | None] = [None] * n
    partial_path = cache_path.with_suffix(".partial.npz") if cache_path else None
    if partial_path and partial_path.exists():
        z = np.load(partial_path)
        if z["done_mask"].shape[0] == n:
            for i in range(n):
                if z["done_mask"][i]:
                    result[i] = z["embs"][i]
            print(f"[stage2] resumed {int(z['done_mask'].sum())}/{n}", flush=True)

    batches: list[tuple[int, list[str]]] = []
    for i in range(0, n, batch_size):
        chunk = texts[i:i + batch_size]
        if all(result[i + j] is not None for j in range(len(chunk))):
            continue
        batches.append((i, chunk))
    print(f"[stage2] embedding: {n} texts, {len(batches)} batches x {batch_size}, "
          f"{workers} workers, model={model_name}", flush=True)

    def do_batch(start: int, chunk: list[str]) -> tuple[int, list[np.ndarray]]:
        payload = {"model": model_name, "input": chunk}
        for attempt in range(10):
            try:
                r = session.post(url, headers=headers, json=payload, timeout=180)
                r.raise_for_status()
                data = r.json().get("data", [])
                vecs = [np.asarray(d["embedding"], dtype=np.float32) for d in data]
                if len(vecs) != len(chunk):
                    raise RuntimeError(f"got {len(vecs)} vecs for {len(chunk)}")
                return start, vecs
            except Exception as e:
                wait = min(60, 2 ** attempt)
                print(f"  [batch@{start} retry {attempt+1}/10] {e}; sleep {wait}s",
                      flush=True)
                time.sleep(wait)
        raise RuntimeError(f"batch@{start} exhausted retries")

    def save_partial() -> None:
        if partial_path is None:
            return
        first = next((r for r in result if r is not None), None)
        if first is None:
            return
        dim = first.shape[0]
        stacked = np.zeros((n, dim), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        for i in range(n):
            if result[i] is not None:
                stacked[i] = result[i]
                mask[i] = True
        tmp = partial_path.with_name(partial_path.stem + ".tmp.npz")
        np.savez(tmp, embs=stacked, done_mask=mask)
        tmp.replace(partial_path)

    done_count = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(do_batch, s, c) for s, c in batches]
        for fut in as_completed(futures):
            try:
                start, vecs = fut.result()
            except Exception as e:
                print(f"  [batch failed] {e}", flush=True)
                continue
            for j, v in enumerate(vecs):
                result[start + j] = v
            done_count += 1
            if done_count % 10 == 0 or done_count == len(batches):
                elapsed = time.time() - t0
                rate = done_count / elapsed if elapsed > 0 else 0
                eta = (len(batches) - done_count) / rate if rate > 0 else 0
                print(f"  [stage2] {done_count}/{len(batches)} batches "
                      f"({elapsed:.0f}s, eta {eta:.0f}s)", flush=True)
                save_partial()

    missing = [i for i in range(n) if result[i] is None]
    if missing:
        print(f"[stage2] WARNING: {len(missing)} texts failed permanently; "
              f"backfilling with mean vector", flush=True)
        done_stack = np.stack([r for r in result if r is not None])
        mean_vec = done_stack.mean(axis=0)
        for i in missing:
            result[i] = mean_vec

    embs = np.stack(result)  # type: ignore[arg-type]
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    embs = embs.astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
        print(f"[stage2] cached embeddings -> {cache_path}", flush=True)
        if partial_path and partial_path.exists():
            partial_path.unlink()
    return embs


# ------------------------------ clustering ------------------------------

def hdbscan_labels(embs: np.ndarray, mcs: int, ms: int | None = None) -> np.ndarray:
    from sklearn.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                   metric="euclidean", cluster_selection_method="eom"
                   ).fit_predict(embs)


def kmeans_labels(embs: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=8, random_state=seed,
                  max_iter=300).fit_predict(embs)


def agglomerative_labels(embs: np.ndarray, distance_threshold: float) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    # cosine distance = 1 - cosine similarity; unit-norm embeddings so this
    # is well-defined
    return AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    ).fit_predict(embs)


def summarize(labels: np.ndarray, recs: list[dict[str, Any]], name: str
              ) -> dict[str, Any]:
    label_to_idxs: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        label_to_idxs[int(lab)].append(i)
    n_noise = len(label_to_idxs.pop(-1, []))
    sizes = sorted((len(v) for v in label_to_idxs.values()), reverse=True)
    n_clusters = len(sizes)
    total = sum(sizes)
    purities: list[float] = []
    for _, idxs in label_to_idxs.items():
        dom_c = Counter(recs[i]["domain"] for i in idxs)
        top = dom_c.most_common(1)[0][1]
        purities.append(top / max(sum(dom_c.values()), 1))
    print(f"[{name:32s}] clusters={n_clusters:3d}  noise={n_noise:5d}  "
          f"clustered={total:5d}  "
          f"size p50={sizes[len(sizes)//2] if sizes else 0:4d}  "
          f"size max={sizes[0] if sizes else 0:4d}  "
          f"purity mean={sum(purities)/max(len(purities),1):.2f}")
    return {"name": name, "n_clusters": n_clusters, "n_noise": n_noise,
            "sizes": sizes,
            "domain_purity_mean": sum(purities) / max(len(purities), 1)}


# ------------------------------ per-cluster pack ------------------------------

def extract_avoid_candidates(texts: list[str], top_k: int = 8) -> list[str]:
    hits: Counter[str] = Counter()
    for t in texts:
        for m in KGAP_NEG_RE.finditer(t):
            s = m.group(1).strip()
            if len(s) < 12 or len(s) > 240:
                continue
            s = re.sub(r"\s+", " ", s)
            hits[s] += 1
    return [s for s, _ in hits.most_common(top_k)]


def per_cluster_pack(
    label: int,
    idxs: np.ndarray,
    embs: np.ndarray,
    recs: list[dict[str, Any]],
    n_exemplars: int = 5,
    n_image_sample: int = 8,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    rng = rng or random.Random(0)
    sub_embs = embs[idxs]
    centroid = sub_embs.mean(axis=0)
    centroid /= (np.linalg.norm(centroid) + 1e-9)
    sims = sub_embs @ centroid
    order = np.argsort(-sims)
    exemplar_local = order[:n_exemplars]
    exemplar_records: list[dict[str, Any]] = []
    for li in exemplar_local:
        r = recs[idxs[li]]
        exemplar_records.append({
            "record_id": r["record_id"],
            "domain": r["domain"],
            "question": r["question"],
            "image_path": r["image_path"],
            "vfp": r["vfp"],
            "kgap": r["kgap"],
            "execution_trace": r.get("execution_trace") or [],
            "final_answer": r.get("final_answer") or "",
            "sim_to_centroid": float(sims[li]),
        })
    kgap_texts = [recs[i]["kgap"] for i in idxs if recs[i].get("kgap")]
    avoid_candidates = extract_avoid_candidates(kgap_texts, top_k=8)
    dom_counter = Counter(recs[i]["domain"] for i in idxs)
    all_with_img = [int(i) for i in idxs if recs[i].get("image_exists")]
    rng.shuffle(all_with_img)
    image_sample_ids, image_sample_paths = [], []
    for gi in all_with_img[:n_image_sample]:
        image_sample_ids.append(recs[gi]["record_id"])
        image_sample_paths.append(recs[gi]["image_path"])
    return {
        "cluster_id": int(label),
        "size": int(len(idxs)),
        "domain_distribution": dict(dom_counter),
        "exemplars": exemplar_records,
        "avoid_candidates": avoid_candidates,
        "image_sample_ids": image_sample_ids,
        "image_sample_paths": image_sample_paths,
    }


def commit_labels(labels: np.ndarray, embs: np.ndarray,
                  recs: list[dict[str, Any]], out_path: Path, seed: int = 0
                  ) -> None:
    rng = random.Random(seed)
    label_to_idxs: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        label_to_idxs[int(lab)].append(i)
    label_to_idxs.pop(-1, None)
    packs: list[dict[str, Any]] = []
    for lab, idx_list in sorted(label_to_idxs.items(), key=lambda kv: -len(kv[1])):
        packs.append(per_cluster_pack(
            lab, np.asarray(idx_list, dtype=np.int64), embs, recs, rng=rng,
        ))
    if out_path.exists():
        backup = out_path.with_suffix(".prev.bak.jsonl")
        shutil.copy2(out_path, backup)
        print(f"[commit] backed up existing -> {backup.name}")
    with out_path.open("w") as f:
        for p in packs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[commit] wrote {len(packs)} clusters -> {out_path}")


# ------------------------------ main ------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="text-embedding-3-small")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hdb-mcs-grid", type=str, default="",
                    help="HDBSCAN min_cluster_size values to probe "
                         "(default off — HDBSCAN was empirically unsuitable "
                         "for this text distribution; pass explicit values to "
                         "re-enable)")
    ap.add_argument("--hdb-ms-grid", type=str, default="5,10,15",
                    help="HDBSCAN min_samples values to probe")
    ap.add_argument("--agg-tau-grid", type=str, default="0.35,0.40,0.45,0.50,0.55",
                    help="Agglomerative cosine distance thresholds to probe")
    ap.add_argument("--kmeans-k-grid", type=str, default="15,20,25,30",
                    help="KMeans k values to probe")
    ap.add_argument("--commit", type=str, default="",
                    help="e.g. `hdbscan:30:10` or `agg:0.45` to write u_clusters.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    recs = load_records()
    print(f"[stage2] loaded {len(recs)} records", flush=True)

    # ---- T ----
    t_cands = mine_t(recs, top_n=8)
    with T_PATH.open("w") as f:
        for c in t_cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"[stage2] wrote {len(t_cands)} T candidates -> {T_PATH}")
    for c in t_cands[:16]:
        print(f"  T[{c['kind']:15s}] w={c['w']:5d} share={c['share']:.3f}  "
              f"{c['chain']}")

    # ---- U ----
    texts = [build_u_text(r) for r in recs]
    cache_path = OUT_DIR / f"u_embeddings_{args.model.replace('/', '_')}_v2.npy"
    embs = embed_texts(texts, model_name=args.model, batch_size=args.batch_size,
                       workers=args.workers, cache_path=cache_path)

    print()
    print("=" * 78)
    print("Probe pass — no commit unless --commit is set")
    print("=" * 78)
    hdb_mcs = [int(x) for x in args.hdb_mcs_grid.split(",") if x.strip()]
    hdb_ms = [int(x) for x in args.hdb_ms_grid.split(",") if x.strip()]
    agg_taus = [float(x) for x in args.agg_tau_grid.split(",") if x.strip()]

    label_cache: dict[str, np.ndarray] = {}
    for mcs in hdb_mcs:
        for ms in hdb_ms:
            labels = hdbscan_labels(embs, mcs, ms)
            key = f"hdbscan:{mcs}:{ms}"
            summarize(labels, recs, key)
            label_cache[key] = labels
    for tau in agg_taus:
        labels = agglomerative_labels(embs, tau)
        key = f"agg:{tau}"
        summarize(labels, recs, key)
        label_cache[key] = labels
    kmeans_ks = [int(x) for x in args.kmeans_k_grid.split(",") if x.strip()]
    for k in kmeans_ks:
        labels = kmeans_labels(embs, k, seed=args.seed)
        key = f"kmeans:{k}"
        summarize(labels, recs, key)
        label_cache[key] = labels

    if args.commit:
        print()
        configs = [c.strip() for c in args.commit.split(",") if c.strip()]
        for cfg in configs:
            if cfg not in label_cache:
                raise SystemExit(f"unknown config '{cfg}'; "
                                 f"available: {sorted(label_cache)}")
            # tag output filename by config so multiple can coexist
            safe = cfg.replace(":", "_").replace(".", "p")
            out_path = OUT_DIR / f"u_clusters_{safe}.jsonl"
            print(f"[commit] writing configuration: {cfg} -> {out_path.name}")
            commit_labels(label_cache[cfg], embs, recs, out_path, seed=args.seed)


if __name__ == "__main__":
    main()
