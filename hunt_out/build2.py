"""Build the integer-weight candidate, check parity with the research code, then run the zip in isolation.

Run from the repo root: .venv/Scripts/python.exe -u hunt_out/build2.py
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
from serving2 import scene_keys_int

ZIP = OUT / "submission_int.zip"
EXPECTED = OUT / "int_expected.pkl"


def research_model():
    """The all-data refit of fit.py, rounded exactly as the held-out CV rounded each fold."""
    sys.path.insert(0, str(OUT))
    import fit  # noqa: E402  (loads the research frame)
    w = np.round(np.load(OUT / "coefboth.npy") / 1.07)
    prior = pickle.load(open(OUT / "model_all.pkl", "rb"))["model"]
    model = {"weights": [(t, float(v)) for t, v in zip(fit.terms, w) if v != 0],
             "suffixes": frozenset(prior[4]), "gap": 46.0, "bonus": .5}
    return fit, w, model


def parity(fit, w, model):
    """The serving function must flag exactly the rows that predict() flags on all 40 albums."""
    from div import groups
    d = fit.d
    gp = groups(d, False)
    later = d.groupby(gp).cumcount().to_numpy() > 0
    ref = fit.predict(fit.A @ w + .5 * later, gp)
    flags = np.zeros(len(d), bool)
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        f, _ = scene_keys_int(x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(),
                              x.pred_story.to_numpy(), counts, model)
        flags[x.index.to_numpy()] = f == "Y"
    bad = int((flags != ref).sum())
    print("parity mismatches", bad, "of", len(d), "; flagged", int(flags.sum()))
    assert bad == 0
    fit.quality("candidate (all-data weights, in-sample)", flags)
    keys = (d.album + "|" + d.event_id.astype(str)).to_numpy()
    assert len(set(keys)) == len(keys)
    pd.Series(flags, index=keys).to_pickle(EXPECTED)


def source():
    original = (ROOT / "solution_pipeline.py").read_text(encoding="utf8")
    additions = [
        ("class SolutionPipeline:", inspect.getsource(scene_keys_int) + "\n\nclass SolutionPipeline:"),
        ('        self.type_vectorizer = self._load("type_vectorizer.pkl")',
         '''        self.choice_model = self._load("scene_choice_int.pkl")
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
                flags, _ = scene_keys_int(titles_cnt, gists, seconds, story_ids, counts, model)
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


def build(model):
    entries = {"solution_pipeline.py": source(),
               "pipeline_data/scene_choice_int.pkl": pickle.dumps(model, protocol=5)}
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
import numpy as np
import pandas as pd
sys.path.insert(0, sys.argv[1])
import solution_pipeline as sp
p = sp.SolutionPipeline()
expected = pd.read_pickle(sys.argv[3])
bad = total = 0
saved = []
for path in sorted(Path(sys.argv[2]).glob("*.txt")):
    a = pd.read_csv(path, sep="\t").drop(columns=["key_photo", "story_type", "story_id"])
    out = p.process_album(a)
    assert p.choice_active
    got = out.set_index("event_id").key_photo.eq("Y")
    got.index = [path.stem + "|" + str(e) for e in got.index]
    exp = expected.loc[got.index]
    bad += int((got.to_numpy() != exp.to_numpy()).sum()); total += len(got)
    saved.append(got)
pd.concat(saved).to_pickle(sys.argv[4])
print("zip vs research flags on 40 albums: mismatches", bad, "of", total)
'''
ZIPFLAGS = OUT / "int_zipflags.pkl"


def verify():
    runner = RUNNER.replace("scene_choice.pkl", "scene_choice_int.pkl")
    with tempfile.TemporaryDirectory(prefix="int_check_") as tmp:
        folder = Path(tmp) / "extracted"
        with zipfile.ZipFile(ZIP) as archive:
            assert set(archive.namelist()) == {"solution_pipeline.py", "pipeline_data/scene_choice_int.pkl",
                                               *("pipeline_data/" + k for k in FILES)}
            archive.extractall(folder)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-u", "-c", runner, str(folder), str(ROOT / "train")],
                       check=True, cwd=tmp, env=env, timeout=300)
        subprocess.run([sys.executable, "-I", "-u", "-c", ALL40, str(folder), str(ROOT / "train"), str(EXPECTED), str(ZIPFLAGS)],
                       check=True, cwd=tmp, env=env, timeout=900)


def score_zip(fit):
    """Mismatches come from quota: research used the shipped flag count, the zip the count model's quota."""
    d = fit.d
    got = pd.read_pickle(ZIPFLAGS).loc[(d.album + "|" + d.event_id.astype(str)).to_numpy()].to_numpy()
    fit.quality("zip end-to-end on 40 train albums (in-sample weights)", got)
    fit.quality("zip, same rows, old selector", d.old.to_numpy())


if __name__ == "__main__":
    fit, w, model = research_model()
    print("nonzero weights", len(model["weights"]), dict(model["weights"][:12]))
    parity(fit, w, model)
    build(model)
    verify()
    score_zip(fit)
