"""Learn ordinary caption weights on the scene choices made at inference."""

from itertools import product


def refit(data, weights, selector):
    """Jointly fit overlapping cues, using related words to break ties.

    A term can change the frame, its subject cap, and every later pick. The
    unit of training here is a complete affected story, including frames
    without that term. Neither the distinct-title path nor Noise uses it.
    """
    ordinary = data.loc[~data.unique & data.story.ne("Noise")].copy()
    stories = ordinary.groupby(["album", "story"], sort=False).ngroup()
    current = weights.copy()
    # "exposed" already covers "overexposed". Do not count a third copy.
    current.pop("overexposed", None)
    portrait = weights.get("portrait", 0)
    scenic = (weights.get("landscape", 0) + weights.get("fireworks", 0)) / 2
    positive = range(6)

    def best_weights(sample, terms, domain, prior):
        truth = sample.key.to_numpy()

        def objective(values):
            proposal = current | dict(zip(terms, values))
            flags = selector(sample, sample.story, {"weights": proposal})
            errors = int(((flags == "Y") != truth).sum())
            distance = sum(abs(w - p) for w, p in zip(values, prior))
            return errors, distance, sum(map(abs, values)), values

        return min(product(domain, repeat=len(terms)), key=objective)

    for terms, domain, prior in (
        (("pose", "exposed"), positive, (portrait, portrait)),
        (("hug", "huge"), positive, (weights.get("kiss", 0), 0)),
        (("sunset",), positive, (scenic,)),
        (("bouquet",), positive, (weights.get("rings", 0),)),
        (("sign",), range(-5, 1), (weights.get("bill", 0),)),
        (("graduate",), positive, (0,)),
    ):
        # The first term is a substring of all the others in its block.
        hit = ordinary.text.str.contains(terms[0], regex=False)
        if not hit.any():
            continue
        sample = ordinary.loc[stories.isin(stories[hit])].reset_index(drop=True)
        best = best_weights(sample, terms, domain, prior)
        current.update(zip(terms, best))
    return {term: value for term, value in current.items() if value}


# BEGIN EMBEDDED CODE
def frame_starts(data):
    """Use changes in subject and place to interpret short runs of titles."""
    boundary = data.album.ne(data.album.shift()) | data.story.ne(data.story.shift())
    change = boundary | data.title.ne(data.title.shift())
    run = change.groupby(change.cumsum()).transform("size")
    gap = data.ts.diff()
    location = data["loc"].str.lower()
    known = ~location.isin(["", "-"]) & ~data.Labels.isin(["", "-"])
    comparable = known & known.shift(fill_value=False)
    moved = location.ne(location.shift())
    switched = data.Labels.ne(data.Labels.shift())
    continuation = comparable & ~moved & ~switched & (run == 1) & (gap <= 180)
    repeated = (run >= 3) | ((run == 2) & comparable & moved & switched)
    split = change & (((gap >= 46) & ~continuation) | ((gap >= 10) & repeated))
    return boundary | split.where(~data.temp, ~data["var"])
