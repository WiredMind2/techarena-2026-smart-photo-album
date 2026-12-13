"""Build the type-aware re-ranker candidate and run it in isolation.

Run from the repo root after train_rerank.py: .venv/Scripts/python.exe -u hunt_out/build4.py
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
from check_choice import OUT, ROOT
from serving4 import scene_candidates4, scene_keys_rerank

ZIP = OUT / "submission_rerank.zip"
PKL = "scene_choice_rerank.pkl"
FLAGS = OUT / "rerank_zipflags.pkl"


def source():
    original = (ROOT / "solution_pipeline.py").read_text(encoding="utf8")
    code = inspect.getsource(scene_candidates4) + "\n\n" + inspect.getsource(scene_keys_rerank)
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
    ]
    for anchor, replacement in additions:
        assert original.count(anchor) == 1, f"pipeline has changed at {anchor}"
        original = original.replace(anchor, replacement)
    compile(original, "solution_pipeline.py", "exec")
    return original.encode("utf8")


def build():
    model = pickle.load(open(OUT / "rerank_model.pkl", "rb"))
    entries = {"solution_pipeline.py": source(), "pipeline_data/" + PKL: pickle.dumps(model, protocol=5)}
    for file in FILES:
        entries["pipeline_data/" + file] = (ROOT / "pipeline_data" / file).read_bytes()
    with zipfile.ZipFile(ZIP, "w") as archive:
        for name, blob in sorted(entries.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 12, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
    assert ZIP.stat().st_size < 45_000_000
    print(ZIP, ZIP.stat().st_size, "bytes, sha256", hashlib.sha256(ZIP.read_bytes()).hexdigest())


ALL40 = r'''
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, sys.argv[1])
import solution_pipeline as sp
p = sp.SolutionPipeline()
assert p.choice_model["layer"] is not None
saved = []
for path in sorted(Path(sys.argv[2]).glob("*.txt")):
    a = pd.read_csv(path, sep="\t").drop(columns=["key_photo", "story_type", "story_id"])
    out = p.process_album(a)
    assert p.choice_active
    got = out.set_index("event_id").key_photo.eq("Y")
    got.index = [path.stem + "|" + str(e) for e in got.index]
    saved.append(got)
pd.concat(saved).to_pickle(sys.argv[3])
print("40 albums processed")
'''


def verify():
    runner = RUNNER.replace("scene_choice.pkl", PKL)
    with tempfile.TemporaryDirectory(prefix="layer_check_") as tmp:
        folder = Path(tmp) / "extracted"
        with zipfile.ZipFile(ZIP) as archive:
            assert set(archive.namelist()) == {"solution_pipeline.py", "pipeline_data/" + PKL,
                                               *("pipeline_data/" + k for k in FILES)}
            archive.extractall(folder)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-u", "-c", runner, str(folder), str(ROOT / "train")],
                       check=True, cwd=tmp, env=env, timeout=300)
        subprocess.run([sys.executable, "-I", "-u", "-c", ALL40, str(folder), str(ROOT / "train"), str(FLAGS)],
                       check=True, cwd=tmp, env=env, timeout=900)


def score():
    sys.path.insert(0, str(OUT))
    import fit
    d = fit.d
    key = (d.album + "|" + d.event_id.astype(str)).to_numpy()
    got = pd.read_pickle(FLAGS).loc[key].to_numpy()
    fit.quality("rerank zip end-to-end (in-sample)", got)
    prev = OUT / "layer_zipflags.pkl"
    if prev.exists():
        fit.quality("layer zip end-to-end", pd.read_pickle(prev).loc[key].to_numpy())


if __name__ == "__main__":
    build()
    verify()
    score()
