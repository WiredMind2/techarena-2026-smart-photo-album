"""Use activity, visible expressions and differences within each burst for rare titles."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hunt_out.serving7 import burst_features
from solution_pipeline import caption_feature_text


def train_expressive(data):
    t = data[data.unique & data.story.ne("Noise")]
    if t.key.nunique() < 2:
        return None
    x, _, _, _ = burst_features(t, 46)
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.001, max_iter=500)
    ).fit(expressive_features(t, x), t.key)


# BEGIN EMBEDDED CODE
def expressive_features(t, x):
    """Separate title, gist, and structured action and facial-expression evidence."""
    pats = {
        "impaired": r"blur|cut off|cutting off|partly|overexpos|closed|thumb|blink|half hidden|blocks?|in the way|obscur|out of (?:focus|frame)|obstruct|crop|smear|shake|smudg|underexpos|tilted|unfocused|dark frame|lens flare",
        "variation": r"zoom|farther|further|second|different|closer|close.up|wider|from (?:a|the|one) side|off.centre|edge|partial|detail|slight|top of|sideways|low angle|foreground|only|mid-|corner|behind|turning away|crooked|tight|in front of the (?:lens|camera)|back of",
        "blank": r"dark|empty|bare|sign|queue|entrance|door|screen|paper|menu|ticket|bill|app |document|poster|label|map|receipt|notice|resting|information|wallet|price|fence|board|locker|bench|chairs|sitting",
        "happy": r"grin|smil|laugh|gigg|excite|cheer|beaming|delight|celebrat|proud|kiss|joy|happy|chuckl|playful|silly|amusement|teeth|beaming|ecstatic",
        "express": r"hug|embrac|cheek|kiss|arm[s]? (?:around|over|round)|hand in hand|holding hands|arms? (?:up|raised|open|spread|out)|wav(?:e|ing)|winking|jump|shout|applaud|clapp|high.fiv|celebrat|cheer|point|raise|grin|thumbs.up|open.mouth|pulling a face|laugh|bowing",
        "pose": r"selfie|posing|pose|to the camera|at (?:the )?(?:camera|lens)|look.*(?:camera|lens)|portrait|photo|facing|side by side|standing together|for the camera",
        "bright": r"golden|glow|light|sunset|sunrise|last light|rainbow|orange|dusk|snow|silhouette|panorama|lights|sparkl|summit|confetti|colour|firework|illumina|spotlight|bright|cloud|reflection|night|flame",
        "milestone": r"\bfirst\b|last |final|winner|finish|medal|cake|candle|toast|champagne|diploma|team|ring[s]?\b|ceremony|trophy|summit|wreath|confetti|sparkler|gift|bouquet|group photo|cutting|kiss|bride|graduate|banner|altar|victory|goal |encore|vow|sunset|sunrise|presents?",
        "people": r"friends?|family|father|mother|sister|brother|girl|boy|son |daughter|grand|aunt|couple|team|classmate|two |three |four |together|group|people|<humans|guests|pair |bride|groom|children",
        "motion": r"run|slide|sliding|fly|mid.air|lift|waving|lean|kick|throw|fall|handing|jump|dance|dancing|twirl|sing|spin|carrying|leap|splash|spray|pour|sway|holding up|rais|standing|wiping|point|bending|showing|head back|walk",
        "artist": r"singer|guitar|drums?|orchestra|musician|song|band|performance|music|costume|dancer|solo|saxophone|instructor|piano|violin|suit|dress|speaker|bride|graduate|groom|veil|choir|procession|parade",
        "photo": r"first|portrait|selfie|group|photo|family|posing|together|team|couple|two friends|three friends|four friends|side by side|arms around|arm around",
        "parallel": r"overhead|wider|angled|further|slightly|closer|higher|shifted|blur|lower|tilt|narrow|turned|top of|edge|turned|close-up|repeated|unfocused|different|side view|half|held low|seen from",
    }
    out = []
    names = []
    for key, p in pats.items():
        for n, r in zip(
            ["t", "g", "a"],
            [t.title.str.lower(), t.gist.str.lower(), t.Caption.str.lower()],
        ):
            out.append(r.str.contains(p).astype(float))
            names.append(n + key)
    ex = r"hug|embrace|kiss|point|smil|grin|laugh|beam|cheer|proud|waves?|waving|mischiev|pos(?:ing|e)|excited|playful|looking at (?:the )?(?:camera|lens)|head back|holding up|eyes wide|thumbs up|raised|clapp|open.mouth|having fun|face|counting"
    for k, r in [("face", r"facial_expression"), ("doing", r"action")]:
        t1 = t.Caption.str.lower().str.findall('"' + r + '": "([^"]+)"').str.join(" ")
        out.extend(
            [
                t1.str.contains(ex).astype(float),
                t1.str.contains(
                    "grin|smil|laugh|cheer|delight|joy|happy|proud|beaming|playful|excited"
                ).astype(float),
                t1.str.contains(
                    "closed|neutral|serious|obscured|hidden|blur|not visible|turned away|down|back|tired|focused|concentrat|looking away"
                ).astype(float),
            ]
        )
        names.extend([k + "active", k + "pos", k + "neg"])
    features = pd.concat(out, axis=1).set_axis(names, axis=1)
    for name in pats:
        features[name] = features[[j + name for j in ["t", "g", "a"]]].max(axis=1)
    # Fixed structural fields returned by burst_features, without the old lexical cues.
    base = [
        "first",
        "last",
        "R",
        "J",
        "m",
        "pos",
        "deviate",
        "human",
        "portrait",
        "n",
        "any",
        "clen",
        "glen",
        "named",
    ]
    return pd.concat([x[base], features], axis=1)


def incidental_documents(d, ids):
    """Small administrative inserts in otherwise authored events."""
    unique = d.unique.to_numpy()
    if not unique.any():
        return ids
    out = np.asarray(ids, dtype=object).copy()
    gap = d.ts.diff()
    doc = d.Labels.eq("document") | d.title.str.lower().str.contains(
        r"\b(?:bill|receipt|wristband|chat|ticket|reservation|qr code|app|map|poster|menu|card|text panel|label|plan|screenshot|screen|booklet|notice|invitation|programme|sign|information board)\b"
    )
    switch = d.Labels.ne(d.Labels.shift()) & d["loc"].ne(d["loc"].shift())
    first = gap.between(15, 120) & doc & (gap.ge(46) | switch)
    same = np.r_[False, out[1:] == out[:-1]]
    remove = (
        (first | (first.shift(fill_value=False) & gap.lt(12) & doc)) & same & unique
    )
    # Avoid removing large runs or weakening sessions that are already small.
    room = d.groupby(out).ts.transform("size")
    count = remove.groupby(out).transform("sum")
    out[remove & (count <= room / 5) & (room - count >= 7)] = "Noise"
    return out


def expressive_score(data, x, scene, model):
    """Score visible activity first, then favor the stronger photo within each burst."""
    t = data.loc[x.index]
    encoder, student = model["semantic"]
    concepts = student.predict(encoder.transform(t.Caption.map(caption_feature_text)))
    prior = (concepts - concepts.mean()) / max(float(concepts.std()), 1e-6)
    ranker = model.get("expressive")
    if ranker is None:
        return pd.Series(
            model["rare_ranker"].decision_function(x) + prior, index=x.index
        )
    pred = ranker.decision_function(expressive_features(t, x))
    z = pred / max(float(pred.std()), 1e-6)
    score = pd.Series(z + 0.6 * prior, index=x.index)
    return score - 0.25 * score.groupby(scene).transform("mean")
