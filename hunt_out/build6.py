"""Candidate 6 = submission_type.zip (balanced type model, flattened type text, type-aware re-ranker)
plus the burst rule for unique-title albums (serving5.unique_keys).

Parity before packaging:
  * non-unique albums: serving5 flags == serving4 flags (unchanged path)
  * unique albums: serving5 flags == the research rule in eval_out/choice/unique_rules.py (gap 30, person +2, first +2)
Run from the repo root after train_rerank.py: .venv/Scripts/python.exe -u hunt_out/build6.py
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

from build import FILES, RUNNER
from build5 import SCORE, FLAG_OLD, FLAG_NEW, fit_type
from check_choice import OUT, ROOT
import serving4
from serving5 import scene_candidates4, unique_keys, scene_keys_rerank

ZIP = OUT / "submission_unique.zip"
PKL = "scene_choice_rerank.pkl"
UNIQUE = {"u_gap": 30.0, "u_person": 2.0, "u_first": 2.0}


def model():
    m = pickle.load(open(OUT / "rerank_model.pkl", "rb"))
    return dict(m, **UNIQUE)


def parity(m):
    sys.path.insert(0, str(OUT))
    import div  # research frame (loads profile2 + integer weights)
    d = div.d
    old = pickle.load(open(OUT / "rerank_model.pkl", "rb"))
    new_flags = np.zeros(len(d), bool); old_flags = np.zeros(len(d), bool)
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        args = (x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(), x.pred_story.to_numpy(), counts)
        types = x.pred_type.astype(str).tolist()
        new_flags[x.index.to_numpy()] = scene_keys_rerank(*args, m, types)[0] == "Y"
        old_flags[x.index.to_numpy()] = serving4.scene_keys_rerank(*args, old, types)[0] == "Y"
    uni = d.album.isin(["bologna", "krakow"]).to_numpy()
    assert (d.fam.eq("unique").to_numpy() == uni).all()
    bad_nonu = int((new_flags != old_flags)[~uni].sum())
    # research rule for unique albums
    w = np.round(np.load(OUT / "coefboth.npy") / 1.07)
    S0 = div.A @ w
    person = d.tag.isin(["Human", "Humans"]).to_numpy().astype(float)
    st = d.pred_story
    same = (d.dt < UNIQUE["u_gap"]) | d.title.eq(d.title.shift())
    g = (~same | d.album.ne(d.album.shift()) | st.ne(st.shift())).cumsum()
    first = (d.groupby(g).cumcount().to_numpy() == 0).astype(float)
    ref = div.predict(S0 + UNIQUE["u_person"] * person + UNIQUE["u_first"] * first, g, reverse=True)
    bad_uni = int((new_flags != ref)[uni].sum())
    print("parity: non-unique rows changed vs serving4", bad_nonu, "| unique rows vs research rule", bad_uni)
    assert bad_nonu == 0 and bad_uni == 0
    div.quality("candidate flags (in-sample re-ranker, research frame)", new_flags)
    div.quality("serving4 flags (same frame)", old_flags)


def source():
    original = (ROOT / "solution_pipeline.py").read_text(encoding="utf8")
    code = "\n\n".join(inspect.getsource(f) for f in (scene_candidates4, unique_keys, scene_keys_rerank))
    additions = [
        ("class SolutionPipeline:", code + "\n\nclass SolutionPipeline:"),
        ("        key_photo = self._select_key_photos(ordered, story_ids, cols)",
         "        self._row_types = [str(t) for t in types]\n        key_photo = self._select_key_photos(ordered, story_ids, cols)"),
        ('        self.type_vectorizer = self._load("type_vectorizer.pkl")',
         f'''        self.choice_model = self._load("{PKL}")
        self.choice_active = False
        self.type_vectorizer = self._load("type_vectorizer.pkl")'''),
        ("            titles=titles_cnt)\n\n        members:",
         '''            titles=titles_cnt)
        self.choice_active = False
        model = getattr(self, "choice_model", None)
        if model is not None and any(titles_cnt):
            try:
                gists = [str(parse_caption(c).get("<GIST>", "")) if isinstance(c, str) else ""
                         for c in ordered[cols["caption"]].tolist()]
                seconds = np.where(valid_cnt, ts_cnt * 1e-9, np.nan)
                row_types = getattr(self, "_row_types", None)
                if row_types is None or len(row_types) != len(titles_cnt):
                    row_types = [""] * len(titles_cnt)
                try:
                    flags, _ = scene_keys_rerank(titles_cnt, gists, seconds, story_ids, counts, model, row_types)
                except Exception:
                    flags, _ = scene_keys_rerank(titles_cnt, gists, seconds, story_ids, counts,
                                                 dict(model, layer=None), row_types)
                self.choice_active = True
                return flags
            except Exception:
                self.choice_active = False

        members:'''),
        (FLAG_OLD, FLAG_NEW),
    ]
    for anchor, replacement in additions:
        assert original.count(anchor) == 1, f"pipeline has changed at {anchor}"
        original = original.replace(anchor, replacement)
    compile(original, "solution_pipeline.py", "exec")
    return original.encode("utf8")


def build(m, type_model):
    entries = {"solution_pipeline.py": source(), "pipeline_data/" + PKL: pickle.dumps(m, protocol=5)}
    for file in FILES:
        entries["pipeline_data/" + file] = (ROOT / "pipeline_data" / file).read_bytes()
    entries["pipeline_data/type_model.pkl"] = pickle.dumps(type_model, protocol=5)
    with zipfile.ZipFile(ZIP, "w") as archive:
        for name, blob in sorted(entries.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
    assert ZIP.stat().st_size < 45_000_000
    print(ZIP, ZIP.stat().st_size, "bytes, sha256", hashlib.sha256(ZIP.read_bytes()).hexdigest())
    return sorted(entries)


def verify(names):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for zp, tag in [(ZIP, "unique candidate"), (OUT / "submission_type.zip", "type candidate")]:
        with tempfile.TemporaryDirectory(prefix="uniq_check_") as tmp:
            folder = Path(tmp) / "extracted"
            with zipfile.ZipFile(zp) as archive:
                archive.extractall(folder)
                if zp == ZIP:
                    assert sorted(archive.namelist()) == names
            if zp == ZIP:
                subprocess.run([sys.executable, "-I", "-u", "-c", RUNNER.replace("scene_choice.pkl", PKL), str(folder),
                                str(ROOT / "train")], check=True, cwd=tmp, env=env, timeout=300)
            subprocess.run([sys.executable, "-I", "-u", "-c", SCORE, str(folder), str(ROOT / "train"),
                            str(ROOT / "kit_dl/local_score.py"), tag], check=True, cwd=tmp, env=env, timeout=900)


if __name__ == "__main__":
    m = model()
    parity(m)
    names = build(m, fit_type())
    verify(names)
