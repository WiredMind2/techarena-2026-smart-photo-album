"""Build and verify the context candidate from the archived server-tested base."""

import hashlib
import os
import pickle
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import train7
from build import FILES, RUNNER
from build5 import FLAG_NEW, FLAG_OLD, SCORE, fit_type
from threadpoolctl import threadpool_limits
from train7 import ROOT

BASE = ROOT / "submissions" / "best_submission_20261213_sub58545_89.3.zip"
BASE_HASH = "73e7925bcd3de8654b403073af47b267e10c2bfbc812b0c8bad2404882531de0"
ZIP = ROOT / "submissions" / "submission_context.zip"
ARTIFACT = "scene_choice_rerank.pkl"


def source():
    src = (ROOT / "solution_pipeline.py").read_text("utf8")
    additional = (
        Path(__file__)
        .with_name("serving7.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    replacements = [
        (FLAG_OLD, FLAG_NEW),
        ("class SolutionPipeline:", additional + "\n\nclass SolutionPipeline:"),
        (
            '        self.type_vectorizer = self._load("type_vectorizer.pkl")',
            f'''        self.choice_model = self._load("{ARTIFACT}")
        self.context_model = self.choice_model
        self.choice_active = False
        self.type_vectorizer = self._load("type_vectorizer.pkl")''',
        ),
        (
            "    type_char_vectorizer=None,\n) -> np.ndarray:",
            "    type_char_vectorizer=None,\n    context=None,\n) -> np.ndarray:",
        ),
        (
            "            types = dict(zip(stories.keys(), (str(p) for p in preds)))",
            """            types = dict(zip(stories.keys(), (str(p) for p in preds)))
            if context is not None:
                try:
                    types = context_types(context, stories, type_model.predict_log_proba(matrix), type_model.classes_)
                except (TypeError, ValueError, IndexError, KeyError, AttributeError):
                    pass  # Keep the balanced classifier's predictions for malformed optional metadata.""",
        ),
        (
            "        types = _predict_story_types(",
            """        context = None
        model = getattr(self, "context_model", None)
        if model is not None and _valid.all():
            ctx = photo_context(ordered, cols, ts_ns[order] * 1e-9, model["suffixes"])
            if ctx.title.ne("").mean() >= .75 and ctx.gist.ne("").mean() >= .75:
                story_ids = context_groups(ctx, story_ids, model)
                context = (ctx, model)
        types = _predict_story_types(""",
        ),
        (
            '            getattr(self, "type_char_vectorizer", None),\n        )',
            '            getattr(self, "type_char_vectorizer", None),\n            context=context,\n        )',
        ),
        (
            "        key_photo = self._select_key_photos(ordered, story_ids, cols)",
            """        self.choice_active = context is not None and getattr(self, "choice_model", None) is not None
        if self.choice_active:
            key_photo = highlighted(context[0], story_ids, self.choice_model)
        else:
            key_photo = self._select_key_photos(ordered, story_ids, cols)""",
        ),
    ]
    for anchor, new in replacements:
        assert src.count(anchor) == 1, anchor
        src = src.replace(anchor, new)
    compile(src, "solution_pipeline.py", "exec")
    return src


def base_entries():
    if BASE.exists():
        assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_HASH
        with zipfile.ZipFile(BASE) as z:
            return {f"pipeline_data/{p}": z.read(f"pipeline_data/{p}") for p in FILES}
    # The archived ZIP is ignored by git. A new checkout can refit its one
    # changed base artifact from the original training albums.
    entries = {
        f"pipeline_data/{p}": (ROOT / "pipeline_data" / p).read_bytes() for p in FILES
    }
    entries["pipeline_data/type_model.pkl"] = pickle.dumps(fit_type(), protocol=5)
    return entries


def build(model, output=ZIP, *, script=None, label="context"):
    entries = base_entries()
    entries["solution_pipeline.py"] = (source() if script is None else script).encode("utf8")
    entries["pipeline_data/" + ARTIFACT] = pickle.dumps(model, protocol=5)
    # A failed verification never replaces a previously verified archive.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="context_", dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with zipfile.ZipFile(path, "w") as z:
            for name, blob in sorted(entries.items()):
                info = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
                info.external_attr = 0o644 << 16
                z.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED)
        assert path.stat().st_size < 45_000_000
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist()) == sorted(entries)
            assert z.testzip() is None
            dst = Path(tmp) / "extracted"
            z.extractall(dst)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )

        def check(script, *args):
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-u",
                    "-c",
                    script,
                    str(dst),
                    str(ROOT / "train"),
                    *args,
                ],
                check=True,
                cwd=tmp,
                env=env,
                timeout=900,
            )

        check(
            RUNNER.replace("scene_choice.pkl", ARTIFACT).replace(
                "[albums[0], albums[3]]", "[albums[0], albums[2], albums[3]]"
            )
        )
        check(
            SCORE.replace(
                '("story_type", "segmentation", "highlights")',
                '("story_type", "segmentation", "highlights", "total")',
            ),
            str(ROOT / "kit_dl/local_score.py"),
            label,
        )
        path.replace(output)
    print(
        output,
        output.stat().st_size,
        "bytes, sha256",
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build(train7.fit(train7.albums()))
