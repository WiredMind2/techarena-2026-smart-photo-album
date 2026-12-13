"""Prefer distinct moments when nearby bursts are also good portraits."""

import numpy as np
import pandas as pd


# BEGIN EMBEDDED CODE
def portrait_pressure(frames, labels, margin):
    """Sum soft support from at most two bursts on each side in the same story."""
    # The input is in score order. Recover capture order by scene number.
    ordered = frames.sort_values("scene")
    story = ordered.story.to_numpy()
    person = labels.loc[ordered.index].isin(["portrait", "gathering"]).to_numpy()
    z = margin.loc[ordered.index].to_numpy()
    confidence = person / (1.0 + np.exp(-2.0 * z.clip(-30, 30)))
    pressure = np.zeros(len(story))
    for distance in (1, 2):
        same = story[:-distance] == story[distance:]
        pressure[:-distance] += confidence[distance:] * same
        pressure[distance:] += confidence[:-distance] * same
    return pd.Series(person * pressure, index=ordered.index).reindex(frames.index)
