"""Utilities for staging source images into the experience store."""

import hashlib
import os
import shutil
from typing import List, Tuple


def _sha1_of_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _staged_filename(src_path: str, sha1: str) -> str:
    base = os.path.basename(src_path)
    stem, ext = os.path.splitext(base)
    ext = ext.lower() if ext else ""
    return f"{sha1[:12]}_{stem}{ext}"


def stage_image(store_dir: str, src_path: str) -> Tuple[str, str]:
    if not src_path or not os.path.isfile(src_path):
        raise FileNotFoundError(f"image not found: {src_path}")
    images_dir = os.path.join(store_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    sha1 = _sha1_of_file(src_path)
    fname = _staged_filename(src_path, sha1)
    dst = os.path.join(images_dir, fname)
    if not os.path.exists(dst):
        try:
            os.link(src_path, dst)
        except (OSError, AttributeError):
            shutil.copy2(src_path, dst)
    return os.path.join("images", fname), sha1


def stage_images(
    store_dir: str,
    src_paths: List[str],
) -> Tuple[List[str], List[str]]:
    rels: List[str] = []
    shas: List[str] = []
    for p in src_paths or []:
        try:
            rel, sha = stage_image(store_dir, p)
            rels.append(rel)
            shas.append(sha)
        except FileNotFoundError as e:
            print(f"[image_store] skip missing image: {e}")
    return rels, shas


def absolute(store_dir: str, relpath: str) -> str:
    """Resolve a stored relative path back to absolute."""
    return os.path.join(store_dir, relpath)
