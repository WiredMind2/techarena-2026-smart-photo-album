"""Build a decomposition probe: identical pipeline, one output column forced.

``p1`` forces key_photo to "-" (isolates the highlights term); ``p2``
forces story_type to "-" (isolates the categorization term).  Verifies the
probe with the same hard gates plus a cross-column check: the two columns
NOT targeted by the probe must be identical to the unpatched pipeline's
output on the same album (Opus finding 6 — a probe must not move what it
does not mean to move).

Usage:  .venv/Scripts/python.exe -I src/build_probe.py [p1|p2]
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

SOURCE = ROOT / "solution_pipeline.py"
PROBE_DIR = ROOT / "probes" / "probe_p1"
ANCHOR = '        out["key_photo"] = result["key_photo"].to_numpy()\n        return out'
PATCH = '        out["key_photo"] = result["key_photo"].to_numpy()\n        out["key_photo"] = "-"  # P1 probe: isolate the highlights term\n        return out'
ANCHOR_P2 = '        out["story_type"] = result["story_type"].to_numpy()\n        out["key_photo"] = result["key_photo"].to_numpy()'
PATCH_P2 = '        out["story_type"] = result["story_type"].to_numpy()\n        out["story_type"] = "-"  # P2 probe: isolate the categorization term\n        out["key_photo"] = result["key_photo"].to_numpy()'


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "p1"
    anchor, patch = (ANCHOR, PATCH) if which == "p1" else (ANCHOR_P2, PATCH_P2)
    out_dir = PROBE_DIR if which == "p1" else ROOT / "probes" / "probe_p2"
    zip_name = f"submission_{which}.zip"
    src = SOURCE.read_text(encoding="utf-8")
    if src.count(anchor) != 1:
        raise SystemExit(f"FAIL: anchor found {src.count(anchor)} times; probe build refused")
    probe_dir = out_dir / "solution"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    probe_dir.mkdir(parents=True)
    (probe_dir / "solution_pipeline.py").write_text(src.replace(anchor, patch), encoding="utf-8")
    data_dir = ROOT / "pipeline_data"
    if data_dir.is_dir():
        shutil.copytree(data_dir, probe_dir / "pipeline_data")

    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(probe_dir / "solution_pipeline.py", "solution_pipeline.py")
        for p in sorted((probe_dir / "pipeline_data").rglob("*")):
            if p.is_file():
                zf.write(p, str(p.relative_to(probe_dir)))
    size_mb = zip_path.stat().st_size / 1e6
    if size_mb > 45:
        raise SystemExit(f"FAIL: probe zip {size_mb:.1f} MB")
    print(f"probe zip built: {size_mb:.1f} MB")

    # Isolated import + run: the probe must produce all-"-" in its target
    # column AND match the unpatched pipeline on the other two columns
    # (a probe must not move what it does not mean to move).
    col = "key_photo" if which == "p1" else "story_type"
    other_cols = ["story_id", "story_type", "key_photo"]
    untouched = [c for c in other_cols if c != col]
    runner = f'''
import json, sys, time
import pandas as pd
probe_dir, base_dir, album_csv = sys.argv[1], sys.argv[3], sys.argv[2]
sys.path.insert(0, probe_dir)
from solution_pipeline import SolutionPipeline as ProbePipeline
album = pd.read_csv(album_csv, sep="\\t")
probe_out = ProbePipeline().process_album(album)
assert set(probe_out["{col}"].unique()) <= {{"-"}}, probe_out["{col}"].unique()
sys.path.pop(0)
sys.modules.pop("solution_pipeline", None)
sys.path.insert(0, base_dir)
from solution_pipeline import SolutionPipeline as BasePipeline
base_out = BasePipeline().process_album(album)
for c in {untouched!r}:
    assert (probe_out[c].to_numpy() == base_out[c].to_numpy()).all(), f"probe moved untouchable column {{c}}"
assert len(probe_out) == len(album)
print(json.dumps({{"rows": len(probe_out), "col": "{col}", "cross_column_check": "passed"}}))
'''
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ex = tmp_path / "ex"
        shutil.copytree(probe_dir, ex)
        (tmp_path / "runner.py").write_text(runner, encoding="utf-8")
        album_csv = tmp_path / "album.tsv"
        import pandas as pd

        from src.synth_data import make_album

        df = make_album(n_stories=8, seed=17).drop(columns=["story_id", "story_type", "key_photo"])
        df.to_csv(album_csv, sep="\t", index=False)
        (tmp_path / "cwd").mkdir(exist_ok=True)
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path / "runner.py"), str(ex), str(album_csv), str(ROOT)],
            capture_output=True, text=True, timeout=120,
            cwd=str(tmp_path / "cwd"),
        )
        if proc.returncode != 0:
            raise SystemExit(f"FAIL isolated probe run: {proc.stderr[-500:]}")
        info = proc.stdout.strip().splitlines()[-1]
        print("isolated probe run:", info)
    print(f"{which.upper()} PROBE VERIFIED ->", zip_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
