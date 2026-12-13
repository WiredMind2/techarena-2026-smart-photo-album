"""Agreement between the descriptions of different shots of the same scene."""

import numpy as np
import pandas as pd


# BEGIN EMBEDDED CODE
def burst_consensus(t, scene):
    """Reward recurring details in the burst and representative subjects within it."""
    from collections import Counter

    groups = t.groupby(scene, sort=False).indices.values()

    def shared(strings):
        # Each token contributes the fraction of OTHER frames that mention it.
        # Count tokens once per frame. Even a very long burst stays linear.
        tokens = strings.str.findall(r"[a-z]{3,}").map(set).tolist()
        support = np.zeros(len(t))
        for rows in groups:
            if len(rows) < 2:
                continue
            freq = Counter(word for i in rows for word in tokens[i])
            for i in rows:
                support[i] = sum(freq[w] - 1 for w in tokens[i]) / (len(rows) - 1)
        values = pd.Series(support, index=t.index)
        album = values.groupby(t.album)
        scale = album.transform("std").clip(lower=1e-4)
        return ((values - album.transform("mean")) / scale).fillna(0).clip(-3, 3)

    descriptions = shared(t.Caption.str.lower())
    tags = shared(t.gist.str.findall(r"<(\w+)\d>").str.join(" ").str.lower())
    strength = descriptions.groupby(scene).transform("mean")
    representative = tags - tags.groupby(scene).transform("mean")
    return strength + representative
