"""Stage 2.6 — sub-cluster incoherent clusters, then re-review.

For each cluster that Stage 2.5 flagged coherent=False:
  1. Recover its global record indices (rerun KMeans k=20 seed=0 on full embs to match stage2)
  2. Run KMeans inside with k = number of subgroups VLM proposed
  3. Emit sub-cluster packs with ids <parent>.<0>, <parent>.<1>, ...
Then reuse stage2p5_vlm_sanity's process on the sub-clusters.

Output:
  stage2_outputs/u_subclusters.jsonl          (sub-cluster packs)
  stage2p5_outputs/u_subclusters_reviewed.jsonl (VLM review of subs)
  stage2_outputs/u_clusters_final.jsonl       (13 coherent originals + coherent subs)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage2_mine import (  # type: ignore
    kmeans_labels,
    load_records,
    per_cluster_pack,
    build_u_text,
)
import random

ROOT = Path(__file__).resolve().parent
EMB = ROOT / "stage2_outputs" / "u_embeddings_text-embedding-3-small_v2.npy"
CLUSTERS = ROOT / "stage2_outputs" / "u_clusters.jsonl"
REVIEW = ROOT / "stage2p5_outputs" / "u_clusters_reviewed.jsonl"
SUB_OUT = ROOT / "stage2_outputs" / "u_subclusters.jsonl"
FINAL_OUT = ROOT / "stage2_outputs" / "u_clusters_final.jsonl"


def compose_final(clusters: dict, reviews: dict, subs: list[dict], out_path: Path) -> None:
    """Emit u_clusters_final.jsonl by merging coherent originals + surviving subs.

    Rule:
      - reviews[cid].coherent True  -> keep original, origin='coherent_original'
      - reviews[cid].coherent False AND has surviving subs (>= min_sub_size in stage2p6) -> keep subs,
          drop parent, origin='coherent_sub'
      - reviews[cid].coherent False AND NO surviving subs -> keep parent as origin='incoherent_parent_kept'
    """
    subs_by_parent: dict[int, list[dict]] = {}
    for s in subs:
        subs_by_parent.setdefault(int(s["parent_cluster_id"]), []).append(s)
    final: list[dict] = []
    for cid, oc in sorted(clusters.items(), key=lambda kv: -kv[1]["size"]):
        rev = reviews.get(cid)
        if rev is None or rev.get("coherent") is True:
            oc = dict(oc)
            oc["origin"] = "coherent_original"
            final.append(oc)
            continue
        # incoherent
        parent_subs = subs_by_parent.get(cid) or []
        if parent_subs:
            for s in sorted(parent_subs, key=lambda x: -x["size"]):
                s = dict(s)
                s["origin"] = "coherent_sub"
                final.append(s)
        else:
            oc = dict(oc)
            oc["origin"] = "incoherent_parent_kept"
            final.append(oc)
    with out_path.open("w") as f:
        for pack in final:
            f.write(json.dumps(pack, ensure_ascii=False) + "\n")
    print(f"[stage2.6] wrote {len(final)} final clusters -> {out_path.name}")
    for pack in final:
        print(f"  c{pack['cluster_id']:<6} size={pack['size']:4d} origin={pack['origin']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-full", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sub-size", type=int, default=30,
                    help="drop sub-clusters smaller than this after KMeans")
    args = ap.parse_args()

    embs = np.load(EMB)
    recs = load_records()
    assert len(recs) == embs.shape[0], f"records={len(recs)} embs={embs.shape[0]}"

    # Recover top-level labels (must match stage2's run: same k, same seed).
    labels = kmeans_labels(embs, k=args.k_full, seed=args.seed)

    with open(CLUSTERS) as f:
        original_clusters = {c["cluster_id"]: c for c in map(json.loads, f)}
    with open(REVIEW) as f:
        reviews = {r["cluster_id"]: r for r in map(json.loads, f)}

    # Sanity check: sizes should match.
    for cid, oc in original_clusters.items():
        in_lab = int((labels == cid).sum())
        assert in_lab == oc["size"], (
            f"cluster {cid}: labels-recovered {in_lab} != stored size {oc['size']}. "
            "Seed/k mismatch — re-check stage2_mine params."
        )
    print(f"[stage2.6] recovered {args.k_full} clusters, all sizes match ✓")

    incoherent_cids = [cid for cid, r in reviews.items() if r.get("coherent") is False]
    print(f"[stage2.6] {len(incoherent_cids)} incoherent clusters: {sorted(incoherent_cids)}")

    rng = random.Random(args.seed)
    sub_packs: list[dict] = []
    for cid in sorted(incoherent_cids):
        parent = original_clusters[cid]
        n_sub = max(2, len(reviews[cid].get("subgroups") or []))
        gidxs = np.where(labels == cid)[0]
        sub_embs = embs[gidxs]
        sub_labels = kmeans_labels(sub_embs, k=n_sub, seed=args.seed)
        print(f"  parent c{cid} size={len(gidxs)} k={n_sub} "
              f"-> sub sizes {[int((sub_labels==j).sum()) for j in range(n_sub)]}")
        for j in range(n_sub):
            sub_mask = sub_labels == j
            local_idxs = np.where(sub_mask)[0]
            if len(local_idxs) < args.min_sub_size:
                print(f"    drop sub c{cid}.{j} (size {len(local_idxs)} < {args.min_sub_size})")
                continue
            global_idxs = gidxs[local_idxs]
            pack = per_cluster_pack(
                label=0, idxs=global_idxs, embs=embs, recs=recs, rng=rng,
            )
            pack["cluster_id"] = f"{cid}.{j}"
            pack["parent_cluster_id"] = int(cid)
            pack["parent_title"] = reviews[cid].get("cluster_title")
            sub_packs.append(pack)

    with SUB_OUT.open("w") as f:
        for p in sub_packs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[stage2.6] wrote {len(sub_packs)} sub-clusters -> {SUB_OUT.name}")

    compose_final(original_clusters, reviews, sub_packs, FINAL_OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
