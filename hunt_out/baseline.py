"""Rebuild the reference architecture within each outer fold for a paired test."""
from __future__ import annotations

from collections import Counter
import gc
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solution_pipeline as sp
from src import train_models as tm
from src.official_scorer import INPUT_COLUMNS, score_album


class FoldPipeline(sp.SolutionPipeline):
    @staticmethod
    def _load(filename):
        raise AssertionError(f"attempted disk load: {filename}")

    def _load_stage2_model(self, name):
        raise AssertionError(f"attempted disk load: {name}")

    def _select_key_photos(self, ordered, story_ids, cols):
        if self.stage2_model is False:  # inner fits only consume story IDs
            return np.full(len(ordered), "-")
        return super()._select_key_photos(ordered, story_ids, cols)


def fit_type(train):
    texts, labels = [], []
    for df in train:
        for sid, g in df.groupby("story_id", sort=False):
            if sid != sp.NOISE_ID:
                texts.append(" ".join(map(sp.caption_feature_text, g.Caption)))
                labels.append(g.story_type.iloc[0])
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                           sublinear_tf=True, max_features=200000)
    X = hstack([word.fit_transform(texts), char.fit_transform(texts)], format="csr")
    model = LogisticRegression(C=4, max_iter=2000, random_state=0).fit(X, labels)
    return word, char, model, Counter(labels).most_common(1)[0][0]


def fit(train):
    p = FoldPipeline.__new__(FoldPipeline)
    p.type_vectorizer, p.type_char_vectorizer, p.type_model, p.prior_type = fit_type(train)
    p.type_fallbacks_used = 0
    p.type_photo_vectorizer = p.type_photo_model = None
    p.boundary_vectorizer = p.type_vectorizer
    p.boundary_model = tm.fit_boundary_model(train, p.type_vectorizer)
    p.noise_vectorizer, p.noise_model = tm.fit_noise_model(train)
    p.count_model = tm.fit_count_model(train, p.noise_vectorizer, p.noise_model)
    p.key_vectorizer, p.key_ranker = tm.fit_key_ranker(train, context=True)
    p.stage2_model = False
    p.burst_model = False
    p.stage2_model = tm.fit_stage2_model(train, vars(p), p, context=True)
    assert p.stage2_model.n_features_in_ == 31 and "prev" in p.key_vectorizer.vocabulary_
    return p


def main():
    start = time.monotonic()
    paths = sorted((ROOT / "train").glob("*.txt"))
    assert len(paths) == 40
    albums = [pd.read_csv(path, sep="\t") for path in paths]
    stats = []
    for fold, held in enumerate(np.array_split(np.arange(len(albums)), 5)):
        train = [df for i, df in enumerate(albums) if i not in held]
        p = fit(train)
        frames = []
        for i in held:
            album = albums[i]
            pred = p.process_album(album[INPUT_COLUMNS].copy())
            assert p.stage2_path == "fold31"
            assert np.array_equal(pred.event_id, album.event_id)
            stats.append(score_album(pred, album))
            cols = pred[["event_id", "story_id", "story_type", "key_photo"]].copy()
            frames.append(cols.assign(album=paths[i].stem, fold=fold))
        pd.concat(frames).to_csv(ROOT / f"eval_out/review_ref_{fold}.csv", index=False)
        print(f"fold {fold} after {time.monotonic()-start:.1f}s",
              (100 * pd.DataFrame(stats[-len(held):]).mean()).round(3).to_dict(), flush=True)
        del p
        gc.collect()
    print("reference", (100 * pd.DataFrame(stats).mean()).round(3).to_dict())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
