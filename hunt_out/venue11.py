"""Caption provenance, session boundaries and type evidence for authored events."""

import re

import numpy as np

from solution_pipeline import parse_caption


def caption_shapes(data):
    shape = np.asarray([caption_shape(g, l) for g, l in zip(data.gist, data["loc"])])
    authored = ~data.temp & ~data.unique
    pos = data.temp | (authored & data.story.eq("Noise"))
    neg = authored & data.story.ne("Noise")
    names, counts = np.unique(shape[pos], return_counts=True)
    return sorted(set(names[counts >= 2]) - set(shape[neg]))


# BEGIN EMBEDDED CODE
def caption_shape(gist, place):
    """Retain the camera description and discard entity and place names."""
    gist = re.sub(r"<[^/][^>]+>.*?</[^>]+>", "X", gist)
    if place:
        gist = re.sub(
            r" (in|through) " + re.escape(place) + r"(?=[,.]|$)", r" \1 _", gist
        )
    head = gist.split(",")[0].rstrip(".")
    return re.sub(r"beside .*? in _", "beside _ in _", head) + (
        " +" if gist.count("X") > 1 else ""
    )


def event_content(d, ids, model, unique, typical, rare):
    """Use caption provenance only in albums with evidence of inserted templates."""
    keep = np.asarray(ids) != "Noise"
    if unique:
        return keep
    variant = d["var"].to_numpy()
    fallback = keep & ~variant & ~(np.asarray(typical) & rare)
    shapes = set(model.get("caption_shapes", ()))
    if not shapes or keep.all():
        return fallback
    found = variant | np.array(
        [caption_shape(g, l) in shapes for g, l in zip(d.gist, d["loc"])]
    )
    # Protect albums with a novel caption grammar or many false matches.
    if (
        found[~keep].sum() < 6
        or found[~keep].mean() < 0.65
        or (keep & found).sum() > 0.04 * keep.sum()
    ):
        return fallback
    # Leave entirely unsupported regions to the original noise gate.
    secs = d.ts.to_numpy()
    ix = np.flatnonzero(keep & ~found)
    if len(ix) < 6:
        return fallback
    j = np.searchsorted(ix, np.arange(len(d)))
    near = np.minimum(
        np.abs(secs - secs[ix[np.maximum(j - 1, 0)]]),
        np.abs(secs - secs[ix[np.minimum(j, len(ix) - 1)]]),
    )
    return ~found & (keep | (near < 1200))


def separate_activities(d, ids):
    """Detect changes in conditions or overlapping meals and performances."""
    out = np.asarray(ids, dtype=object).copy()
    if d.temp.all():
        return out
    weather = []
    for raw in d.Caption:
        scene = parse_caption(raw).get("<SCENE>")
        value = scene.get("weather") if isinstance(scene, dict) else None
        weather.append(value.strip().lower() if isinstance(value, str) else None)
    weather = np.asarray(weather)
    food = (
        d["loc"]
        .str.lower()
        .str.contains(
            r"\b(?:food|restaurant|dining|grill|lunch|dinner|cafe|café|bistro|canteen|long table)\b"
        )
        .to_numpy()
    )
    labels = d.Labels.to_numpy()
    for sid, ix in d.groupby(out, sort=False).indices.items():
        if sid == "Noise" or d.temp.iat[ix[0]] or len(ix) < 16:
            continue
        w = weather[ix]
        cuts = np.flatnonzero(w[1:] != w[:-1]) + 1
        if (
            len(cuts) == 1
            and 8 <= cuts[0] <= len(ix) - 8
            and w[0] not in (None, "", "-", "unknown")
            and w[-1] not in (None, "", "-", "unknown")
        ):
            out[ix[cuts[0] :]] = str(sid) + "_next"
            continue
        dinner = ix[food[ix]]
        concert = ix[~food[ix]]
        if (
            14 <= len(dinner) <= 55
            and len(concert) >= 24
            and (labels[dinner] == "food").sum() >= 4
            and (labels[concert] == "performance").sum() >= 8
            and (labels[dinner] == "performance").sum() == 0
        ):
            out[dinner] = str(sid) + "_meal"
    return out


def venue_type(result, titles, gists, labels, cats):
    """Resolve ambiguous activities using evidence within the same event."""
    body = " ".join(titles + gists).lower()
    n = len(titles)
    if (
        result == "Concert / Live Show"
        and any(
            c in {"DANCE_STUDIO", "DANCE_HALL", "TABLAO", "FLAMENCO_VENUE"}
            for c in cats
        )
        and labels.count("performance") > 0.3 * n
        and len(re.findall(r"\bdanc(?:e|ers?|ing)\b", body)) > 0.2 * n
    ):
        return "Dance Activity"
    if result == "Mountain Hiking":
        if (
            any(
                c in {"HARBOUR", "MARINA", "FERRY_TERMINAL", "ISLAND", "BEACH"}
                for c in cats
            )
            and len(
                re.findall(r"\b(?:boats?|sea|seaside|coast|beach|waves|grotto)\b", body)
            )
            >= 8
            and not re.search(r"\b(?:summit|hiking|hikers?|ascent)\b", body)
        ):
            return "Beach Outing"
        if (
            any(
                c in {"GARDEN", "ARCHAEOLOGICAL_SITE", "PALACE", "MUSEUM"} for c in cats
            )
            and labels.count("architecture") + labels.count("art") > 0.3 * n
            and labels.count("art") >= 3
            and re.search(
                r"\b(?:ticket|tickets|entry|statue|statues|sculptures?)\b", body
            )
            and not re.search(
                r"\b(?:summit|hiking|hikers?|ascent|climb|uphill)\b", body
            )
        ):
            return "Exhibition / Museum Visit"
    if (
        result == "Beach Outing"
        and n < 28
        and labels.count("activity") + labels.count("action") >= 0.3 * n
        and "BEACH" in cats
        and re.search(r"\b(?:swimming|swim|paddling|wading)\b", body)
    ):
        return "Swimming"
    return result
