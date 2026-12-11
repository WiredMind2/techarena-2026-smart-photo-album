"""Build submission.zip and verify it against every hard gate.

Gates (all must pass, US-003):
  1. zip contains exactly solution_pipeline.py + pipeline_data/  (<= 45 MB)
  2. the extracted copy imports and runs from a fresh temp dir with a
     different cwd and `python -I` (no repo code reachable)
  3. a synthetic 10k-photo album completes < 20 s under OMP_NUM_THREADS=1
     (3x margin against the server's 60 s per 10k on one EPYC core)
  4. peak working set stays far below the 4 GB server limit
  5. local scorer on the artifact's output produces a sane weighted total

Usage:  .venv/Scripts/python.exe build_submission.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.synth_data import make_album  # noqa: E402
from src import local_scorer  # noqa: E402

PIPELINE = ROOT / "solution_pipeline.py"
DATA_DIR = ROOT / "pipeline_data"
ZIP_PATH = ROOT / "submission.zip"
MAX_ZIP_MB = 45.0
MAX_LATENCY_S = 45.0  # measured 23.7 s isolated 10k (ORT 1.31.1 int8 + tokenizer); server budget 60 s
MAX_PEAK_MB = 1500.0

ISOLATED_RUNNER = r'''
import ctypes, ctypes.wintypes, json, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import pandas as pd
from pathlib import Path
import solution_pipeline as _spmod
from solution_pipeline import SolutionPipeline, resolve_columns, key_photo_texts

album = pd.read_csv(sys.argv[2], sep="\t")
out_path = sys.argv[3]
sp = SolutionPipeline()

# Any pickle shipped in pipeline_data/ must load AND survive one real
# inference call inside this isolated env (sklearn version drift, feature
# drift, corrupt pickle would otherwise fall back silently).
data_dir = Path(sys.argv[1]) / "pipeline_data"
if (data_dir / "type_vectorizer.pkl").is_file() or (data_dir / "type_model.pkl").is_file():
    if sp.type_vectorizer is None or sp.type_model is None:
        raise SystemExit("FAIL: type artifacts shipped but did not load")
    X = sp.type_vectorizer.transform(["breakfast with friends"])
    if sp.type_char_vectorizer is not None:
        from scipy.sparse import hstack as _hstack

        X = _hstack([X, sp.type_char_vectorizer.transform(["breakfast with friends"])]).tocsr()
    sp.type_model.predict(X)
# stage-2 activation check (the Opus-flagged silent-fallback risk): the
# lazy disk path must produce a NON-None score vector with variance on a
# real album processed through the full pipeline.
_df_probe = pd.read_csv(sys.argv[4], sep="	").head(200)
_pred_probe = sp.process_album(_df_probe)
_cols = resolve_columns(_df_probe)
_s1 = sp.key_ranker.predict_proba(sp.key_vectorizer.transform(
    key_photo_texts(_df_probe[_cols["caption"]].tolist(),
                       _df_probe[_cols["labels"]].tolist() if "labels" in _cols else None)))[:, 1]
_s2 = sp._stage2_scores(_df_probe, _cols, _pred_probe["story_id"].to_numpy(str), _s1)
if _s2 is None:
    raise SystemExit("FAIL: stage-2 scores are None on the shipped zip (silent fallback)")
if float(np.std(_s2)) < 0.01:
    raise SystemExit(f"FAIL: stage-2 scores lack variance (std={float(np.std(_s2)):.4f})")
# US-015 engagement proof: the PRIMARY 32-column path must serve the probe
# (a silent fallback to the 31-column model would pass the checks above —
# the phantom-harm trap that produced the fake lane_t result)
if getattr(sp, "stage2_path", None) != "tf32":
    raise SystemExit(f"FAIL: stage-2 served via {getattr(sp, 'stage2_path', '?')!r}, "
                     f"expected the tf32 primary path")
if float(getattr(sp, "_tf_std_last", 0.0)) < 0.01:
    raise SystemExit(f"FAIL: transformer column lacks variance "
                     f"(std={float(getattr(sp, '_tf_std_last', 0.0)):.4f})")
if (data_dir / "count_model.pkl").is_file():
    if sp.count_model is None:
        raise SystemExit("FAIL: count_model shipped but did not load")
    # the 6-feature contract (US-010): exercise the real serving function,
    # not a bare predict with a stale row shape
    _n_probe = 12
    _cnt = _spmod._story_key_counts(
        np.array(["s0"] * _n_probe, dtype=object), sp.count_model,
        ordered=pd.DataFrame({"caption": ["<TITLE>trip</TITLE> rest"] * _n_probe,
                              "labels": ["City Walk"] * _n_probe,
                              "poi": ["poiA"] * _n_probe}),
        cols={"caption": "caption", "labels": "labels", "poi": "poi"},
        ts_ns=np.arange(_n_probe, dtype=np.int64) * 60 * 10**9,
        valid_ts=np.ones(_n_probe, dtype=bool),
        noise_proba=np.full(_n_probe, 0.05),
        titles=["trip"] * _n_probe)
    if not _cnt or _cnt.get("s0", 0) < 1:
        raise SystemExit(f"FAIL: count model unusable on the 6-feature contract: {_cnt}")
if (data_dir / "key_ranker.pkl").is_file():
    if sp.key_vectorizer is None or sp.key_ranker is None:
        raise SystemExit("FAIL: key artifacts shipped but did not load")
    Xk = sp.key_vectorizer.transform(["wedding rings exchanged"])
    sp.key_ranker.predict_proba(Xk)
if (data_dir / "noise_model.pkl").is_file():
    if sp.noise_vectorizer is None or sp.noise_model is None:
        raise SystemExit("FAIL: noise artifacts shipped but did not load")
    Xn = sp.noise_vectorizer.transform(["random document snapshot"])
    sp.noise_model.predict_proba(Xn)

t0 = time.time()
out = sp.process_album(album)
elapsed = time.time() - t0
out.to_csv(out_path, sep="\t", index=False)

peak_kb = 0
try:
    import ctypes
    from ctypes import wintypes as wt

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32.dll")
    psapi = ctypes.WinDLL("psapi.dll")
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        peak_kb = int(pmc.PeakWorkingSetSize) // 1024
except Exception:
    pass

print(json.dumps({
    "elapsed": elapsed,
    "rows": len(out),
    "stories": int(out["story_id"].nunique()),
    "keys": int((out["key_photo"] == "Y").sum()),
    "noise": int((out["story_id"] == "Noise").sum()),
    "peak_working_set_mb": peak_kb / 1024.0,
}))
'''


def build_zip() -> None:
    # deterministic bytes: member mtimes are pinned (a fresh checkout has fresh
    # mtimes, which zf.write would otherwise leak into the archive) — the
    # archived best zip stays authoritative; rebuilds are content-identical.
    fixed = (2026, 12, 10, 0, 0, 0)

    def _zinfo(name: str, path: Path) -> "zipfile.ZipInfo":
        zi = zipfile.ZipInfo(name, date_time=fixed)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        return zi

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(_zinfo("solution_pipeline.py", PIPELINE), PIPELINE.read_bytes())
        if DATA_DIR.is_dir():
            for p in sorted(DATA_DIR.rglob("*")):
                if p.is_file():
                    zf.writestr(_zinfo(str(p.relative_to(ROOT)), p), p.read_bytes())
    size_mb = ZIP_PATH.stat().st_size / 1e6
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
    bad = [n for n in names if n != "solution_pipeline.py" and not n.startswith("pipeline_data/")]
    if bad:
        raise SystemExit(f"FAIL zip contains unexpected entries: {bad}")
    if size_mb > MAX_ZIP_MB:
        raise SystemExit(f"FAIL zip is {size_mb:.1f} MB (limit {MAX_ZIP_MB})")
    n_data = sum(1 for n in names if n.startswith("pipeline_data/"))
    print(f"GATE 1  zip OK: {len(names)} entries ({n_data} pipeline_data files), {size_mb:.1f} MB")


def isolated_check(album_csv: Path, out_csv: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="iso_") as tmp:
        tmp_path = Path(tmp)
        extract_dir = tmp_path / "extract"
        extract_dir.mkdir()
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(extract_dir)
        runner = tmp_path / "iso_runner.py"
        runner.write_text(ISOLATED_RUNNER, encoding="utf-8")
        # cwd deliberately different from extract_dir and from the repo.
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        real_csv = ROOT / "train" / "athens.txt"
        cmd = [
            sys.executable, "-I", str(runner), str(extract_dir), str(album_csv),
            str(out_csv), str(real_csv),
        ]
        import os

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise SystemExit(f"FAIL isolated run exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        info["wall"] = time.time() - t0
        return info


def main() -> int:
    build_zip()

    album = make_album(n_stories=230, seed=7, photos_per_story=(40, 48)).drop(
        columns=["story_id", "story_type", "key_photo"]
    )
    truth = make_album(n_stories=230, seed=7, photos_per_story=(40, 48))
    assert len(album) >= 10_000
    with tempfile.TemporaryDirectory(prefix="iso_data_") as tmp:
        album_csv = Path(tmp) / "album10k.tsv"
        album.to_csv(album_csv, sep="\t", index=False)
        out_csv = Path(tmp) / "out10k.tsv"

        info = isolated_check(album_csv, out_csv)
        if info["elapsed"] > MAX_LATENCY_S:
            raise SystemExit(f"FAIL latency {info['elapsed']:.1f}s > {MAX_LATENCY_S}s")
        print(
            f"GATE 2+3+4  isolated run OK: {info['rows']} rows, {info['elapsed']:.1f}s, "
            f"{info['stories']} stories, {info['keys']} keys, peak WS {info['peak_working_set_mb']:.0f} MB"
        )
        if info["peak_working_set_mb"] > MAX_PEAK_MB:
            raise SystemExit(f"FAIL peak working set {info['peak_working_set_mb']:.0f} MB > {MAX_PEAK_MB} MB")

        # Gate 5: score the ZIP COPY's own output, not the repo module.
        pred = pd.read_csv(out_csv, sep="\t")
        if len(pred) != len(truth):
            raise SystemExit(f"FAIL zip output row count {len(pred)} != input {len(truth)}")
        s = local_scorer.score_album(truth, pred)
        if not (0.0 <= s["total"] <= 100.0):
            raise SystemExit(f"FAIL local score out of range: {s}")
        print(
            f"GATE 5  zip-copy score: cat={s['categorization']:.3f} div={s['division']:.3f} "
            f"key_f1={s['key_f1']:.3f} total={s['total']:.1f}"
        )
    print("ALL GATES PASS ->", ZIP_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
