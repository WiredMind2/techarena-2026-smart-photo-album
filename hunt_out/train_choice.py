"""Fit the highlight selector locally. Train once per held-out block, then for deployment."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solution_pipeline as sp

OUT = ROOT / "eval_out" / "choice"
PREFIX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "


def data():
    frames = []
    for j, path in enumerate(sorted((ROOT / "train").glob("*.txt"))):
        df = pd.read_csv(path, sep="\t")
        ns, valid = sp._parse_timestamps(df.timestamp)
        assert valid.all() and (np.diff(ns) > 0).all()
        cap = df.Caption.map(sp.parse_caption)
        frames.append(pd.DataFrame({
            "album": path.stem, "fold": j // 8, "event_id": df.event_id,
            "title": cap.map(lambda c: str(c.get("<TITLE>", ""))),
            "gist": cap.map(lambda c: str(c.get("<GIST>", ""))),
            "true_story": df.story_id, "key": df.key_photo.eq("Y"),
        }))
    assert len(frames) == 40
    return pd.concat(frames, ignore_index=True)


def variants(d):
    """Repeated endings of explicitly labelled camera variants identify later shots."""
    is_variant = d.title.str.contains(PREFIX)
    suffixes = d.loc[is_variant, "gist"].str.rsplit(", ", n=1).str[-1].value_counts()
    return frozenset(suffixes[suffixes >= 15].index)


def runs(d, story, suffixes):
    suffix = d.gist.str.rsplit(", ", n=1).str[-1]
    variant = suffix.isin(suffixes)
    templated = variant.groupby(d.album).transform("mean") > .1
    same = d.title.eq(d.title.shift()).where(~templated, variant)
    cut = ~same | story.ne(story.shift()) | d.album.ne(d.album.shift())
    return cut.cumsum()


def features(d, story, group):
    g = group.groupby(group)
    n = g.transform("size").to_numpy()
    i = g.cumcount().to_numpy()
    last = n - i - 1
    a = d.groupby(["album", story])
    size, order = a.title.transform("size").to_numpy(), a.cumcount().to_numpy()
    return np.column_stack([i / 5, i / n, i == 0, last == 0, np.log1p(last), np.log1p(n),
                            order / size, order == 0, order == size - 1])


def substring_matrix(words, indices, tokens):
    """Binary presence of training words, including matches within longer words."""
    rows, cols = [], []
    for i, word in enumerate(words):
        for lo in range(len(word)-2):
            for hi in range(lo+3, len(word)+1):
                idx = indices.get(word[lo:hi])
                if idx is not None:
                    rows.append(i)
                    cols.append(idx)
    link = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(words), len(indices)))
    mat = (tokens @ link).tocsr()
    mat.data.fill(1.)
    mat.sort_indices()
    return mat


def lexical_matrix(d, words=None, phrases=None):
    texts = (d.title + " " + d.gist).str.replace(r"</?\w+>", " ", regex=True)
    tokenizer = CountVectorizer(token_pattern=r"(?u)\b\w{3,}\b", binary=True, dtype=float)
    tokens = tokenizer.fit_transform(texts)
    vocab = tokenizer.get_feature_names_out()
    if words is None:
        words = [str(t) for t in vocab[tokens.sum(axis=0).A1 >= 8]]
    X = substring_matrix(vocab, {w: i for i, w in enumerate(words)}, tokens)
    bigram = CountVectorizer(binary=True, ngram_range=(2, 2), min_df=40, dtype=float,
                             vocabulary=phrases)
    Y = bigram.fit_transform(texts) if phrases is None else bigram.transform(texts)
    return sparse.hstack([X, Y], format="csr"), words, list(map(str, bigram.get_feature_names_out()))


def make_pool(train, group):
    """Each choice starts with a true key followed by eligible negatives from its story.

    Keep siblings of this key and rows from unselected scenes with unused titles.
    Exclude the alternatives that another selected scene or title already displaces.
    """
    y = train.key.to_numpy()
    title = train.title.to_numpy()
    group = group.to_numpy()
    pool, start = [], []
    for (_, sid), ids in train.groupby(["album", "true_story"], sort=False).indices.items():
        assert sid != "Noise"
        winners = ids[y[ids]]
        others = ids[~y[ids]]
        used = set(title[winners])
        free = ~np.isin(group[others], group[winners])
        free &= np.array([t not in used for t in title[others]], dtype=bool)
        for i in winners:
            rivals = (group[others] == group[i]) | free
            start.append(len(pool))
            pool.append(i)
            pool.extend(others[rivals])
    return np.asarray(pool), np.asarray(start)


def learn(X, pool, start, penalty, scale=.01):
    """Penalized conditional logit. Normalize separately for every choice set."""
    n, dim = X.shape
    XT = X.T.tocsr()
    which = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(pool)]))
    pos = pool[start]

    def loss(w):
        v = (X @ w)[pool]
        m = np.maximum.reduceat(v, start)
        exp = np.exp(v - m[which])
        denom = np.add.reduceat(exp, start)
        value = (m - v[start] + np.log(denom)).sum()
        grad = np.bincount(pool, exp / denom[which], minlength=n)
        grad[pos] -= 1
        norm = np.sqrt(w * w + scale * scale)
        return value + penalty @ norm + .05 * (w @ w), XT @ grad + penalty * w / norm + .1 * w

    fit = minimize(loss, np.zeros(dim), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-8, "maxiter": 400})
    if not fit.success:
        raise RuntimeError(f"Conditional logit failed to converge: {fit.message}")
    return fit.x


def train_model(d, include_unique=False):
    # In albums with mostly unique titles, title repetition is a poor scene proxy.
    albums = d.groupby("album").title
    repeated = albums.transform("nunique") / albums.transform("size") < .6
    train = d[(repeated | include_unique) & d.true_story.ne("Noise")]
    suffixes = variants(train)
    groups = runs(train, train.true_story, suffixes)
    pos = features(train, train.true_story, groups)
    text, words, phrases = lexical_matrix(train)
    X = sparse.hstack([text, pos], format="csr")
    pool, starts = make_pool(train, groups)
    # A second pass shrinks weak lexical effects more strongly. Positional
    # features have their own penalty and are never pruned.
    dim = text.shape[1]
    penalty = np.r_[np.full(dim, 5.), np.full(pos.shape[1], .2)]
    initial = learn(X, pool, starts, penalty)
    penalty[:dim] = 2.5 / (.12 + np.abs(initial[:dim]))
    weights = learn(X, pool, starts, penalty)
    assert np.isfinite(weights).all()
    values = {t: float(w) for t, w in zip(words + phrases, weights[:dim]) if abs(w) >= .45}
    uni = {term: w for term, w in values.items() if " " not in term}
    bi = {term: w for term, w in values.items() if " " in term}
    lengths = sorted(set(map(len, uni)))
    model = (uni, lengths, bi, weights[dim:], tuple(sorted(suffixes)))
    return model, sorted(train.album.unique()), len(starts)


def fingerprint(d):
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--rotate", action="store_true", help="Move each block boundary by four albums")
    mode.add_argument("--include-unique", action="store_true", help="Ablate the repeated-title filter in CV")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    d = data()
    fold = d.fold
    if args.rotate:
        fold = ((pd.factorize(d.album, sort=True)[0] + 4) % 40) // 8
    for i in (range(5) if args.rotate or args.include_unique else ["all", *range(5)]):
        train = d if i == "all" else d[fold != i]
        model, used, n = train_model(train, args.include_unique)
        assert i == "all" or not set(used) & set(d.loc[fold == i, "album"])
        label = f"rotated_{i}" if args.rotate else (f"unfiltered_{i}" if args.include_unique else str(i))
        with (OUT / f"model_{label}.pkl").open("wb") as f:
            pickle.dump({"model": model, "training_hash": fingerprint(train), "used": used}, f)
        print(f"{label} after {time.monotonic()-start:.1f}s, {len(used)} albums, {n} choices, "
              f"{len(model[0])} words, {len(model[2])} phrases, {len(model[4])} endings", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
