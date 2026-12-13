"""Candidate 5: the re-rank ZIP plus a class-balanced type model served on flattened text.

OOF evidence (eval_out/choice/type_cv.py, type_cv2.py): album-mean type accuracy 93.96 (shipped) -> 95.95.
Run from the repo root after build4.py: .venv/Scripts/python.exe -u hunt_out/build5.py
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression

from build import RUNNER
from check_choice import OUT, ROOT

sys.path.insert(0, str(ROOT))
import solution_pipeline as sp  # noqa: E402

SRC = OUT / "submission_rerank.zip"
ZIP = OUT / "submission_type.zip"
FLAG_OLD = '    "serve_flattened_type_text": False,'
FLAG_NEW = '    "serve_flattened_type_text": True,'


def fit_type():
    wv = pickle.load(open(ROOT / "pipeline_data/type_vectorizer.pkl", "rb"))
    cv = pickle.load(open(ROOT / "pipeline_data/type_char_vectorizer.pkl", "rb"))
    shipped = pickle.load(open(ROOT / "pipeline_data/type_model.pkl", "rb"))
    texts, ys = [], []
    for p in sorted((ROOT / "train").glob("*.txt")):
        df = pd.read_csv(p, sep="\t")
        for sid, g in df.groupby("story_id", sort=False):
            if sid != "Noise":
                texts.append(" ".join(sp.caption_feature_text(v) for v in g.Caption))
                ys.append(str(g.story_type.iloc[0]))
    X = hstack([wv.transform(texts), cv.transform(texts)]).tocsr()
    plain = LogisticRegression(max_iter=2000, C=4.0).fit(X, ys)
    agree = (plain.predict(X) == shipped.predict(X)).mean()
    print("refit-plain vs shipped type model agreement on training stories", round(agree, 4), len(ys))
    assert agree > .99, "shipped type model is not reproduced by the recipe"
    model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(X, ys)
    assert list(model.classes_) == list(shipped.classes_)
    return model


def build(model):
    with zipfile.ZipFile(SRC) as src:
        entries = {n: src.read(n) for n in src.namelist()}
    code = entries["solution_pipeline.py"].decode("utf8")
    assert code.count(FLAG_OLD) == 1
    code = code.replace(FLAG_OLD, FLAG_NEW)
    compile(code, "solution_pipeline.py", "exec")
    entries["solution_pipeline.py"] = code.encode("utf8")
    entries["pipeline_data/type_model.pkl"] = pickle.dumps(model, protocol=5)
    with zipfile.ZipFile(ZIP, "w") as archive:
        for name, blob in sorted(entries.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
    print(ZIP, ZIP.stat().st_size, "bytes, sha256", hashlib.sha256(ZIP.read_bytes()).hexdigest())
    return sorted(entries)


SCORE = r'''
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import solution_pipeline as sp
assert sp.DEFAULTS["serve_flattened_type_text"] is True
assert sp.SolutionPipeline().type_model.class_weight == "balanced"
spec = importlib.util.spec_from_file_location("ls", sys.argv[3]); ls = importlib.util.module_from_spec(spec); spec.loader.exec_module(ls)
p = sp.SolutionPipeline(); rows = []
for path in sorted(Path(sys.argv[2]).glob("*.txt")):
    album = pd.read_csv(path, sep="\t")
    pred = p.process_album(album.drop(columns=["key_photo", "story_type", "story_id"]))
    assert p.choice_active
    s = ls.score_album(pred, album); rows.append({k: s[k] for k in ("story_type", "segmentation", "highlights")})
r = pd.DataFrame(rows).mean() * 100
print(sys.argv[4], "in-sample official means:", r.round(2).to_dict())
'''


def verify(names):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for zp, tag in [(ZIP, "type candidate"), (SRC, "rerank (88.7)")]:
        with tempfile.TemporaryDirectory(prefix="type_check_") as tmp:
            folder = Path(tmp) / "extracted"
            with zipfile.ZipFile(zp) as archive:
                archive.extractall(folder)
            if zp == ZIP:
                with zipfile.ZipFile(zp) as archive:
                    assert sorted(archive.namelist()) == names
                runner = RUNNER.replace("scene_choice.pkl", "scene_choice_rerank.pkl")
                subprocess.run([sys.executable, "-I", "-u", "-c", runner, str(folder), str(ROOT / "train")],
                               check=True, cwd=tmp, env=env, timeout=300)
                script = SCORE
            else:
                script = SCORE.replace('assert sp.DEFAULTS["serve_flattened_type_text"] is True', "").replace(
                    'assert sp.SolutionPipeline().type_model.class_weight == "balanced"', "")
            subprocess.run([sys.executable, "-I", "-u", "-c", script, str(folder), str(ROOT / "train"),
                            str(ROOT / "kit_dl/local_score.py"), tag], check=True, cwd=tmp, env=env, timeout=900)


if __name__ == "__main__":
    names = build(fit_type())
    verify(names)
