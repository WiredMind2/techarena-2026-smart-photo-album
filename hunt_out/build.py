"""Build a separate local candidate and exercise the zip from an isolated interpreter."""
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

from check_choice import OUT, ROOT, data, read_model
from serving import scene_keys

ZIP = OUT / "submission_choice.zip"
FILES = ("boundary_model.pkl", "boundary_vectorizer.pkl", "count_model.pkl",
         "key_ranker.pkl", "key_vectorizer.pkl", "noise_model.pkl", "noise_vectorizer.pkl",
         "stage2_model.pkl", "stage2_model_fallback.pkl", "tf_model.onnx", "tf_vocab.txt",
         "type_char_vectorizer.pkl", "type_model.pkl", "type_prior.json", "type_vectorizer.pkl")


def source():
    original = (ROOT / "solution_pipeline.py").read_text(encoding="utf8")
    additions = [
        ("class SolutionPipeline:", inspect.getsource(scene_keys) + "\n\nclass SolutionPipeline:"),
        ('        self.type_vectorizer = self._load("type_vectorizer.pkl")',
         '''        self.choice_model = self._load("scene_choice.pkl")
        self.choice_active = False
        self.type_vectorizer = self._load("type_vectorizer.pkl")'''),
        ("            titles=titles_cnt)\n\n        members:",
         '''            titles=titles_cnt)
        self.choice_active = False
        model = getattr(self, "choice_model", None)
        if model is not None and any(titles_cnt):
            gists = [str(parse_caption(c).get("<GIST>", ""))
                     for c in ordered[cols["caption"]].tolist()]
            flags, _ = scene_keys(titles_cnt, gists, story_ids, counts, model)
            self.choice_active = True
            return flags

        members:'''),
    ]
    for anchor, replacement in additions:
        assert original.count(anchor) == 1, f"pipeline has changed at {anchor}"
        original = original.replace(anchor, replacement)
    compile(original, "solution_pipeline.py", "exec")
    return original.encode("utf8")


def build():
    model = read_model("all", data())
    entries = {"solution_pipeline.py": source(),
               "pipeline_data/scene_choice.pkl": pickle.dumps(model, protocol=5)}
    for file in FILES:
        entries["pipeline_data/" + file] = (ROOT / "pipeline_data" / file).read_bytes()
    with zipfile.ZipFile(ZIP, "w") as archive:
        for name, blob in sorted(entries.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 12, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
    assert ZIP.stat().st_size < 45_000_000
    print(ZIP, ZIP.stat().st_size, "bytes, sha256", hashlib.sha256(ZIP.read_bytes()).hexdigest())


RUNNER = r'''
import ctypes
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
import solution_pipeline as sp

p = sp.SolutionPipeline()
assert p.choice_model is not None and p.boundary_model is not None
assert p.count_model.n_features_in_ == 6
assert p._load_stage2_model("stage2_model_fallback.pkl").n_features_in_ == 31
assert p._load_stage2_model("stage2_model.pkl").n_features_in_ == 32
assert p.type_model.n_features_in_ == len(p.type_vectorizer.vocabulary_) + len(p.type_char_vectorizer.vocabulary_)
assert p.noise_model.n_features_in_ == len(p.noise_vectorizer.vocabulary_)
assert p.key_ranker.n_features_in_ == len(p.key_vectorizer.vocabulary_)
assert sp.DEFAULTS["tf_column"] is False
def inputs(path):
    return pd.read_csv(path, sep="\t").drop(columns=["key_photo", "story_type", "story_id"])
def check(frame):
    pred = p.process_album(frame)
    assert p.choice_active and np.array_equal(pred.event_id, frame.event_id)
    assert pred.key_photo.isin(["-", "Y"]).all() and (pred.key_photo == "Y").any()
    assert pred.loc[pred.story_id == "Noise", "key_photo"].eq("-").all()
    assert pred.loc[pred.story_id != "Noise"].groupby("story_id").key_photo.apply(lambda s: (s == "Y").any()).all()
    return pred.set_index("event_id")[["story_id", "story_type", "key_photo"]].sort_index()
albums = [inputs(path) for path in sorted(Path(sys.argv[2]).glob("*.txt"))[:8]]
for a in [albums[0], albums[3]]:
    out = check(a)
    pd.testing.assert_frame_equal(out, check(a.sample(frac=1, random_state=7)))
    saved = p.choice_model
    p.choice_model = None
    ref = p.process_album(a).set_index("event_id").sort_index()
    assert p.stage2_path == "fallback31" and not p.choice_active
    p.choice_model = saved
    assert out.key_photo.ne(ref.key_photo).any()
    pd.testing.assert_frame_equal(out[["story_id","story_type"]], ref[["story_id","story_type"]])
print("Plain and templated albums: ranker active, shuffled order identical, type and segmentation unchanged")
big = pd.concat(albums, ignore_index=True).iloc[:10000].copy()
assert len(big) == 10000
big.event_id = [f"row_{i:05d}" for i in range(len(big))]
start = time.perf_counter()
out = check(big)
elapsed = time.perf_counter() - start
print("10,000 real-format rows, elapsed", round(elapsed, 3), "s, keys", out.key_photo.eq("Y").sum())
assert elapsed < 45
if sys.platform == "win32":
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("peak", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t * 7)]
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    handle = ctypes.c_void_p(-1)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size)
    print("peak working set", round(counters.peak / 2**20, 1), "MiB")
    assert 0 < counters.peak < 1500 * 2**20
'''


def verify():
    with tempfile.TemporaryDirectory(prefix="rank_check_") as tmp:
        folder = Path(tmp) / "extracted"
        with zipfile.ZipFile(ZIP) as archive:
            assert set(archive.namelist()) == {"solution_pipeline.py", "pipeline_data/scene_choice.pkl",
                                               *("pipeline_data/" + k for k in FILES)}
            archive.extractall(folder)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-u", "-c", RUNNER, str(folder), str(ROOT / "train")],
                       check=True, cwd=tmp, env=env, timeout=180)


if __name__ == "__main__":
    build()
    verify()
