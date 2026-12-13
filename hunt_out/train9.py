"""Train a text-only student from frozen BGE scores inside each training split."""

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import train7
import train8
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hunt_out.serving7 import burst_features

ROOT = train7.ROOT
ENCODER = "BAAI/bge-small-en-v1.5"
# An earlier embedding experiment cached normalized, independent caption vectors.
# Event ids repeat across albums. Verify the texts, order, shape and matrix bytes.
TEXT_SHA = "533540f5f583e3946043389617f008fd4415e04d7a1bba656c492fc7cd7fec1d"
EMBED_SHA = "407d9c7a4fb7825a93605fd176b56fa610881d2f8c3228a4df03f1cc8597f411"


def inputs(df):
    texts = df.Caption.map(train7.sp.caption_feature_text)
    data = json.dumps(
        list(zip(df.event_id, texts)), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(data.encode()).hexdigest(), texts


@lru_cache(maxsize=1)
def frozen():
    path = ROOT / "eval_out" / "embed_bge_small_40albums.npy"
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != EMBED_SHA:
            return {}
    keys = []
    ends = [0]
    for path_in in sorted((ROOT / "train").glob("*.txt")):
        df = pd.read_csv(path_in, sep="\t", usecols=["event_id", "Caption"])
        keys.append(inputs(df)[0])
        ends.append(ends[-1] + len(df))
    if hashlib.sha256("".join(keys).encode()).hexdigest() != TEXT_SHA:
        return {}
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    assert matrix.shape == (ends[-1], 384)
    return {k: matrix[i:j] for k, i, j in zip(keys, ends, ends[1:])}


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(ENCODER, device="cpu")


def vectors(key, texts):
    E = frozen().get(key)
    if E is not None:
        return E
    return encoder().encode(
        texts.tolist(),
        batch_size=256,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def distill(albums, data):
    # Only examples from the supplied training split train the teacher or student.
    pairs = [inputs(a) for a in albums]
    E = np.concatenate([vectors(k, t) for k, t in pairs])
    texts = pd.concat([t for k, t in pairs], ignore_index=True)
    return fit_student(E, texts, data)


def fit_student(E, texts, data):
    """Fit both stages on aligned rows, including when validation withholds activities."""
    assert E.shape == (len(data), 384) and len(texts) == len(data)
    rare = (data.unique & data.story.ne("Noise")).to_numpy()
    teacher = LogisticRegression(C=10, max_iter=400).fit(E[rare], data.key[rare])
    target = teacher.decision_function(E)
    vocab = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=115000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vocab.fit_transform(texts)
    student = Ridge(alpha=0.5, solver="lsqr", tol=0.0002, max_iter=90).fit(
        matrix, target
    )
    return vocab, student


def fit(albums):
    model = train8.fit(albums)
    data, _ = train7.training_data(albums)
    if data.unique.any():
        x, *_ = burst_features(data[data.unique], 46)
        model["rare_ranker"] = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=500)
        ).fit(x, data.key.loc[x.index])
        model["semantic"] = distill(albums, data)
    return model
