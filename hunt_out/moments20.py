"""Burst ranking and calendar evidence for albums with distinct photo titles."""

import numpy as np


def occasion_priors(weights):
    """Initialize related words together before the ordinary story-level fit."""
    prior = weights.copy()
    # Avoid rewarding the noun twice. The fit can still restore the stem.
    prior.pop("celebrat", None)
    for target, related in (
        ("celebration", "cheers"),
        ("vows", "rings"),
        ("sparklers", "candles"),
    ):
        if related in weights:
            prior[target] = weights[related]
    return prior


# BEGIN EMBEDDED CODE
def moment_support(t, score, scene):
    """Prefer distinctive social cues within a burst and pool its frame scores."""
    cues = (
        r"\b(?:sing(?:s|er\w*|ing)?|point\w*|jump\w*|play\w*|proud\w*|hug\w*|"
        r"embrac\w*|kiss\w*|together|laugh\w*|danc\w*|grin\w*|cheer\w*|"
        r"selfie\w*|teeth|group\w*|wav\w*|happy|candid|pos(?:e\w*|ing)|"
        r"portrait\w*|facing|cheek\w*|scream\w*|friend\w*|excit\w*|family|smil\w*)\b"
        r"|looking (?:straight )?at (?:the )?camera|celebrat"
    )

    def mentions(text):
        return text.str.contains(cues, case=False).astype(float)

    detail = (
        0.75 * mentions(t.title)
        + 0.20 * mentions(t.text.str.replace(r"<[^>]+>", " ", regex=True))
        + 0.05 * mentions(t.Caption)
    )
    score = score + 0.75 * (detail - detail.groupby(scene).transform("mean"))

    # Interpolate the maximum and log-sum-exp. Several good options support
    # the scene, but a large number of poor alternatives contributes little.
    relative = score - score.groupby(scene).transform("max")
    support = np.exp(relative).groupby(scene).transform("sum")
    # The base ranker already rewards facial expressions. A field present
    # throughout the burst carries little information about which frame to keep.
    faces = t.Caption.str.contains("facial_expression", regex=False)
    return score + 0.25 * (np.log(support) - faces.groupby(scene).transform("mean"))


def festive_meal(g):
    """Require both a movable feast and repeated evidence of its traditional food."""
    from datetime import date

    try:
        day = date.fromisoformat(g.timestamp.iat[0][:10])
    except (TypeError, ValueError):
        return False
    if day.month not in (1, 2, 3) or day.weekday() not in (1, 3):
        return False

    # Gregorian Easter (Meeus/Jones/Butcher computus).
    year = day.year
    century, within = divmod(year, 100)
    golden = year % 19
    correction = (century - (century + 8) // 25 + 1) // 3
    epact = (19 * golden + century - century // 4 - correction + 15) % 30
    offset = (32 + 2 * (century % 4) + 2 * (within // 4) - epact - within % 4) % 7
    adjust = (golden + 11 * epact + 22 * offset) // 451
    month, index = divmod(epact + offset - 7 * adjust + 114, 31)
    before = (date(year, month, index + 1) - day).days
    foods = {
        52: r"\b(?:p[ąa]czki|p[ąa]czek|faworki|do(?:ugh)?nuts?)\b",  # Fat Thursday
        47: r"\b(?:pancakes?|cr[eê]pes?)\b",  # Shrove Tuesday
    }
    if before not in foods:
        return False
    same_day = g.timestamp.str.startswith(day.isoformat())
    mentions = g.text.str.contains(foods[before], case=False)
    return int((same_day & mentions).sum()) >= max(3, len(g) / 2)
