"""End-to-end album validation of the exact source embedded by build7.

No deployed model can load in these folds. Only process_album sees held inputs.
"""

import argparse
import gc
import sys
import time
from collections import Counter
from types import ModuleType

import build7
import numpy as np
import pandas as pd
import train7
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from train7 import ROOT

from src import train_models as tm

sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import INPUT_COLUMNS, score_album


def implementation(source=build7.source):
    module = ModuleType("candidate")
    module.__file__ = str(
        ROOT / "eval_out" / "no_deployed_pickles" / "solution_pipeline.py"
    )
    # Compile only the local packaging function's source, never album contents.
    exec(compile(source(), module.__file__, "exec"), vars(module))  # noqa: S102

    class FoldPipeline(module.SolutionPipeline):
        @staticmethod
        def _load(name):
            raise AssertionError(f"Forbidden deployed model {name}")

        def _load_stage2_model(self, name):
            raise AssertionError(f"Forbidden stage 2 model {name}")

        def _select_key_photos(self, *args, **kwargs):
            raise AssertionError("Unexpected fallback")

    return FoldPipeline


def fit(pipe, train, fit_choice=train7.fit):
    p = pipe.__new__(pipe)
    p.choice_model = p.context_model = fit_choice(train)
    p.choice_active = False
    texts = []
    labels = []
    for df in train:
        flat = df.Caption.map(train7.sp.caption_feature_text)
        for sid, g in df.groupby("story_id", sort=False):
            if sid != "Noise":
                texts.append(" ".join(flat.loc[g.index]))
                labels.append(g.story_type.iloc[0])
    p.type_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    p.type_char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=200000,
    )
    X = hstack(
        [v.fit_transform(texts) for v in (p.type_vectorizer, p.type_char_vectorizer)],
        format="csr",
    )
    p.type_model = LogisticRegression(
        C=4.0, class_weight="balanced", max_iter=2000, random_state=0
    ).fit(X, labels)
    p.prior_type = Counter(labels).most_common(1)[0][0]
    p.type_photo_model = p.type_photo_vectorizer = None
    p.boundary_vectorizer = p.type_vectorizer
    p.boundary_model = tm.fit_boundary_model(train, p.type_vectorizer)
    p.noise_vectorizer, p.noise_model = tm.fit_noise_model(train)
    assert p.boundary_model is not None and p.choice_model["burst"] is not None
    return p


def run(rotated=False, *, source=build7.source, fit_choice=train7.fit, version="7"):
    begin = time.monotonic()
    pipeline = implementation(source)
    albums = train7.albums()
    groups = np.arange(len(albums))
    if rotated:
        groups = np.random.default_rng(429).permutation(groups)
        # Keep the two rare album examples in distinct folds without using album names.
        d, _ = train7.training_data(albums)
        rare = set(d.album[d.unique].unique())
        assert len(rare) == 2
        where = np.flatnonzero(np.isin(groups, list(rare)))
        if where[0] // 8 == where[1] // 8:
            i = where[0]
            j = (i + 8) % len(groups)
            groups[i], groups[j] = groups[j], groups[i]
    results = []
    predictions = []
    for f, test in enumerate(np.array_split(groups, 5)):
        train = [a for i, a in enumerate(albums) if i not in test]
        p = fit(pipeline, train, fit_choice)
        for i in test:
            a = albums[i]
            pred = p.process_album(a[INPUT_COLUMNS].copy())
            assert p.choice_active and np.array_equal(pred.event_id, a.event_id)
            results.append(dict(fold=f, album=i, **score_album(pred, a)))
            predictions.append(
                pred[["event_id", "story_id", "story_type", "key_photo"]].assign(
                    album_index=i
                )
            )
        print(
            f,
            round(time.monotonic() - begin, 1),
            (100 * pd.DataFrame(results[-len(test) :]).iloc[:, 2:].mean())
            .round(3)
            .to_dict(),
            flush=True,
        )
        del p
        gc.collect()
    out = ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    tag = "rotated" if rotated else "sorted"
    pd.concat(predictions).sort_values("album_index", kind="stable").to_csv(
        out / f"pred{version}_{tag}.csv", index=False
    )
    stats = pd.DataFrame(results)
    assert stats.album.nunique() == len(stats) == 40
    stats.to_csv(out / f"scores{version}_{tag}.csv", index=False)
    print(tag, "40 albums", (100 * stats.iloc[:, 2:].mean()).round(4).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotated", action="store_true")
    with threadpool_limits(limits=1):
        run(ap.parse_args().rotated)
