"""Standalone comparison of a scene with a bounded number of earlier candidates."""

import numpy as np


# BEGIN EMBEDDED CODE
def relation_features(t):
    """Concepts available for every scene, including tags and ordinary caption text."""
    lists = [
        "human",
        "humans",
        "<human1",
        "person|man|woman|people|women|men|child|boy|girl|family|friend|mother|father|bride|groom|player|dancer|couple|guest|crowd|group|selfie|portrait|smil|hug|kiss|laugh|together",
        "person|woman|\\bman\\b|people|women|\\bmen\\b|child|boy|girl|family|friend|mother|father|bride|groom|player|dancer|couple|guest|crowd|group|selfie|portrait|smil|hug|kiss|laugh|together",
        "people|woman|person|\\bman|boy|girl|crowd|friends|together|guests|group|selfie|portrait|smile",
        "portrait|selfie|smile|group|people|person|woman|\\bman\\b",
        "human|selfie|portrait|people|person|smil|friends|together|guest|hug",
        "group|family|people|friend|together|crowd|team|gather|guests|audience|humans",
        "crowd|guest|people|group|human",
        "crowd|people|guest|group|friends|together|team",
        "selfie|portrait|smil|laugh|hug|pose|kiss",
        "run|play|dance|danc|racing|walk|bike|swim|ski|jump|players|athlet|stick|cycling|ride|riding|perform|stage|games?|kick|team|ball|race|band",
        "perform|stage|light|crowd|singer|perform|band|dance",
        "artwork|architecture|scenery",
        "mountain|sky|landscape|sea|path|trail|summit|river|water|park|field|road|beach|panorama|sunset",
        "sky|landscape|panorama|sunset|summit|scenery",
        "scenery|architecture|landscape|sky|path|view",
        "plate|dish|food|drink|meal|coffee|beer|wine|lunch|dinner|breakfast|table|drink|eat|cake|dessert|bar |glass",
        "food|dish|cake|plate|order",
        "plate|food|meal|drink|coffee|wine|glass|dish|dinner|dessert|salad|restaurant",
        "wedding|ceremony|ring|bride|groom|birthday|cake|toast|candles|festival|diploma|medal|race",
        "document|screen|map|sign|ticket|menu|bill|receipt|programme|guide|poster|leaflet|label",
        "animal|pet|dog|cat |bird|plant|flower",
        "goods|vehicle|accessory|appliance|equipment|object|car |clothes|watch",
        "view|sky|scenery|landscape",
        "man|crowd|people|guest|group",
        "close|detail|zoom|near",
        "wide|view|far|distant",
        "document|goods|artwork|food|vehicle",
        "pose|hug|group|selfie|portrait|laugh|smile|family|friends|together",
        "smile|group|laugh|portrait|selfie|crowd|stage|cake|together|guests|dance|festival|family",
    ]
    words = [
        "human",
        "man",
        "woman",
        "person",
        "crowd",
        "group",
        "together",
        "guests",
        "family",
        "friend",
        "people",
        "women",
        "child",
        "girl",
        "boy",
        "face",
        "hair",
        "hat",
        "portrait",
        "selfie",
        "pose",
        "hug",
        "smile",
        "smil",
        "laugh",
        "guest",
        "team",
        "dancer",
        "player",
        "walk",
        "race",
        "run",
        "swim",
        "cycle",
        "ride",
        "pet",
        "bird",
        "dog",
        "artwork",
        "stage",
        "dance",
        "performer",
        "concert",
        "band",
        "singer",
        "light",
        "hands",
        "play",
        "class",
        "festival",
        "camera",
        "background",
        "shot",
        "food",
        "dish",
        "drink",
        "dinner",
        "plate",
        "cake",
        "glass",
        "table",
        "order",
        "bread",
        "candle",
        "menu",
        "label",
        "ticket",
        "screen",
        "map",
        "document",
        "floor",
        "entrance",
        "room",
        "sign",
        "wall",
        "door",
        "behind",
        "sky",
        "tree",
        "sea",
        "mountain",
        "path",
        "trail",
        "lake",
        "sunset",
        "landscape",
        "architecture",
        "scenery",
        "beach",
        "panorama",
        "ground",
        "house",
        "water",
        "building",
        "church",
        "street",
        "flower",
        "art",
        "plant",
        "goods",
        "vehicle",
        "view",
    ]
    A = np.stack([t.text.str.contains(r).to_numpy() for r in lists], 1)
    B = np.column_stack([t.text.str.contains(r, regex=False) for r in words])

    clean = t.text.str.replace(r"<[^>]+>", " ", regex=True)
    expr = [
        r"\b(?:man|woman|person|people|men|women|guests?|child|boy|girl|mother|father|kids?|family|friends?|faces?|group|crowd|couple|bride|groom)\b|selfie|portrait|laugh|smil|hug|together",
        "people|person|woman|\\bman\\b|selfie|group|portrait|friends|smile|hug|together",
        "man|woman|person|people|crowd|group|friend|family|selfie|portrait|guest|together|child|couple|smil|laugh|pose|hug|dancer|singer|faces?|men |team|player|athlete",
        "human|woman|person|people|crowd|group|friend|family|selfie|portrait|guest|together|child|couple|smil|laugh|pose|hug",
        "portrait|selfie|smil|laugh|pose|hug|group|together|family|friends|couple|hand in hand",
        "scenery|landscape|panorama|sunset|sunrise|sky|horizon|beach|sea|coast|shore|trail|mountain|summit|park|lake|river|forest|path",
        "stage|singer|band|music|dance|dancer|perform|show|concert|orchestra|festival|guitar|microphone",
        "danc|play|jump|rac|ski|swim|run|ride|walk|climb|kick|sport|goal|throw|team|cycle|swing|roll|slide|leap|point|lift",
        "group|people|crowd|guest|gather|audience|friends|family|couple|team|together|cheer",
        "human|portrait|person|friend|guest|people|crowd|group",
        "food|cake|plate|meal|glass|drink|wine|beer|cup|coffee|dinner|lunch|breakfast|eat|table|dish|bread|toast|champagne|restaurant|drink",
        "food|cake|plate|meal|drink|wine|beer|coffee|dinner|lunch|breakfast|dish|bread|restaurant|glass",
        "document|ticket|screen|map|bill|label|poster|programme|receipt|sign|menu|notice|paper|card|board|pass",
        "building|facade|church|tower|city|architecture|museum|street|square|statue|sculpture|gallery|artwork|ruins|landmark",
        "view|sky|landscape|panorama|sunset|sunrise|hill|mountain|horizon|summit|trail|lake|river|water|sea|beach|forest|sand|tree",
        "animal|dog|cat |bird|pet|plant|flower|trees|grass|horse",
        "bride|wedding|birthday|ring|ceremony|graduat|candle|medal|troph|confetti|firework|bouquet|cake|toast|celebrat|festival|parade",
        "spread|raised|smil|camera|looking|together|laughing|arms|grin|hug|hold|carrying|portrait|selfie|pose|posing|hand|waving",
        "food|document|goods|vehicle|plant|equipment|accessory|appliance",
        "behind|sky|landscape|horizon|forest|scenery|sand|sea|view|sunset|panorama|mountain|summit",
    ]

    raw = np.column_stack([t.text.str.contains(w) for w in expr])
    cleaned = np.column_stack([clean.str.contains(w) for w in expr])
    return np.column_stack([A, B, raw, cleaned]).astype(np.float32)


def relation_position(t):
    """Rank, score, burst size and remaining story length."""
    g = t.groupby("id7")
    r = t.rank7.values
    n = t.size7.values
    s = t.score7.values
    k = t.goal7.values
    begin = np.arange(len(t)) - r
    return np.column_stack(
        [
            t.temp,
            s / 5,
            s % 1,
            np.clip(r - k, -4, 4) / 2,
            r / 6,
            k / 7,
            np.minimum(t.mlen.to_numpy() / 6, 2),
            n / 12,
            t.index7 / t.length,
            np.clip((s[begin] - s) / 5, 0, 2),
            np.clip((s[np.maximum(begin, np.arange(len(t)) - 1)] - s) / 4, 0, 2),
            t.length / 80,
            g.title.cumcount(ascending=False).clip(upper=5) / 5,
            t.allr - r,
            (t.allr > r),
            g.score7.transform("max") / 9,
            np.ceil(t.length / 20) / 4,
            (r == 3),
            (r == 4),
            (r == 5),
            (r >= 6),
            r < k,
            np.log1p(r) / 2,
        ]
    ).astype(np.float32)


def earlier_scenes(t):
    """Up to 14 real predecessors. Use the current row as padding and mask it."""
    rank = t.rank7.to_numpy()
    i = np.flatnonzero(rank >= 3)
    prefix = i[:, None] - rank[i, None] + np.arange(14)[None, :]
    return i, np.minimum(prefix, i[:, None]), (prefix < i[:, None]).astype(np.float32)


def compare_scenes(t, ensemble):
    """Vectorized NumPy inference. Peak memory is bounded even for large events."""

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -40, 40)))

    def project(x, layers):
        (w, b), (w2, b2) = layers
        z = x @ w + b
        return (z * sigmoid(z)) @ w2 + b2

    i, prior, mask = earlier_scenes(t)
    raw = relation_features(t)
    aux = relation_position(t)
    total = np.zeros(len(i), np.float64)
    for enc, pair, head in ensemble:
        hidden = project(raw, enc)
        for offset in range(0, len(i), 512):
            sl = slice(offset, offset + 512)
            rows = i[sl]
            now = hidden[rows]
            before = hidden[prior[sl]]
            current = np.broadcast_to(now[:, None], before.shape)
            pairs = np.concatenate((current, before, current * before), axis=2)
            response = sigmoid(project(pairs, pair)) * mask[sl, :, None]
            counts = response.sum(1)
            scaled = counts * 3 / mask[sl].sum(1, keepdims=True)
            features = np.column_stack(
                [
                    aux[rows],
                    now,
                    response[:, :3].sum(1) - 1.5,
                    (counts - 2.5).clip(-2, 2),
                    response.max(1),
                    scaled - 1.5,
                ]
            )
            total[sl] += sigmoid(project(features, head)).ravel()
    return total / len(ensemble)
