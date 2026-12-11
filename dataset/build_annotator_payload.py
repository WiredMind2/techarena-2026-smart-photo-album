"""Build the LLM-annotator payload: kit stories (validation) + corpus
stories (labeling), chunked for the gateway (10-20 stories per call).

Each story in the payload:
  {album, story_id, category, photos: [{idx, TITLE, GIST, SCENE}]}
compact fields only (TITLE + GIST + SCENE carry the annotator-relevant
content; MAIN_ENTITY/REST_ENTITY are dropped to keep the payload small).

Usage:  .venv/Scripts/python.exe -I dataset/build_annotator_payload.py
Writes: data/corpus/annotator_payload/kit_chunk_*.json, corpus_chunk_*.json
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

STORIES_PER_CHUNK = 12


def story_payload(album: str, sid: str, cat: str, g: pd.DataFrame) -> dict:
    photos = []
    true_keys = []
    for i, (_, r) in enumerate(g.iterrows()):
        cap = {}
        try:
            cap = json.loads(r["Caption"]) if isinstance(r["Caption"], str) else {}
        except Exception:
            pass
        scene = cap.get("<SCENE>", {}) or {}
        if str(r.get("key_photo", "-")) == "Y":
            true_keys.append(i)
        photos.append({
            "idx": i,
            "TITLE": str(cap.get("<TITLE>", "")),
            "GIST": str(cap.get("<GIST>", "")),
            "SCENE": {k: str(v) for k, v in (scene.items() if isinstance(scene, dict) else [])},
        })
    out = {"album": album, "story_id": sid, "category": cat, "photos": photos}
    if true_keys:
        out["true_keys"] = true_keys
    return out


def main() -> int:
    out_dir = ROOT / "data" / "corpus" / "annotator_payload"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()

    # kit stories (validation slice)
    kit_stories = []
    for p in sorted(glob.glob(str(ROOT / "train" / "*.txt"))):
        album = Path(p).stem
        df = pd.read_csv(p, sep="\t")
        for sid, g in df.groupby("story_id", sort=False):
            kit_stories.append(story_payload(
                album, sid, str(g["Labels"].iloc[0]), g))
    kit_stories = [s for s in kit_stories if s["photos"]]
    print(f"kit stories: {len(kit_stories)}")

    # corpus stories (labeling slice)
    corpus_stories = []
    for p in sorted(glob.glob(str(ROOT / "data" / "corpus" / "skeletons" / "*.tsv"))):
        album = Path(p).stem
        df = pd.read_csv(p, sep="\t")
        for sid, g in df.groupby("story_id", sort=False):
            if sid == "Noise":
                continue
            corpus_stories.append(story_payload(
                album, sid, str(g["Labels"].iloc[0]), g))
    corpus_stories = [s for s in corpus_stories if len(s["photos"]) >= 3]
    print(f"corpus stories (>=3 photos): {len(corpus_stories)}")

    def chunk(stories, prefix):
        n = 0
        for i in range(0, len(stories), STORIES_PER_CHUNK):
            chunk = stories[i:i + STORIES_PER_CHUNK]
            path = out_dir / f"{prefix}_chunk_{n:04d}.json"
            path.write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
            n += 1
        return n

    nk = chunk(kit_stories, "kit")
    nc = chunk(corpus_stories, "corpus")
    print(f"chunks: kit={nk} corpus={nc} (12 stories each)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
