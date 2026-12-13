"""Reconcile short interruptions with capture times and nearby venue evidence."""

import numpy as np
import pandas as pd


# BEGIN EMBEDDED CODE
def interval_groups(d, before_documents, proposals):
    """Refine membership without moving the bursts used for highlight ranking."""
    unique = d.unique.to_numpy()
    if not unique.any():
        return proposals
    raw = np.asarray(before_documents, dtype=object)
    out = np.asarray(proposals, dtype=object).copy()
    t = d.ts.to_numpy()
    doc = d.Labels.eq("document").to_numpy()
    cat = d.POI_cat.to_numpy()
    n = len(d)

    # A document photographed at the normal cadence of a visit can belong to
    # that visit. A second document in a short interruption can be incidental too.
    for i in np.flatnonzero(unique & doc & (out == "Noise")):
        if i == 0 or i + 1 == n or raw[i - 1] == "Noise":
            continue
        before, after = t[i] - t[i - 1], t[i + 1] - t[i]
        if (
            raw[i - 1] == raw[i + 1]
            and unique[i - 1]
            and unique[i + 1]
            and 90 <= before <= 240
            and 90 <= after <= 240
            and cat[i] not in ("", "-")
            and cat[i - 1] == cat[i] == cat[i + 1]
        ):
            out[i] = raw[i - 1]
        elif (
            i + 2 < n
            and unique[i - 1 : i + 3].all()
            and doc[i + 1]
            and raw[i - 1] == out[i + 1] == raw[i + 2]
            and 15 <= before <= 120
            and after <= 120
            and t[i + 2] - t[i + 1] > 120
        ):
            out[i + 1] = "Noise"

    # Anchor only to original retained shots. Recovered shots cannot extend
    # a chain. Look both ways since concurrent events can alternate in time.
    anchor = pd.Series(np.where(unique & (out != "Noise"), np.arange(n), np.nan))
    venue = d.POI.reset_index(drop=True)
    by_venue = anchor.groupby(venue, sort=False)
    prev = by_venue.ffill().fillna(-1).to_numpy(dtype=int)
    nxt = by_venue.bfill().fillna(-1).to_numpy(dtype=int)
    gap = unique & (raw == "Noise") & ~doc
    edges = np.flatnonzero(np.diff(np.r_[False, gap, False]))
    for lo, hi in edges.reshape(-1, 2):
        # A small isolated insert just after another shot is often incidental.
        # Favor an uninterrupted burst, a longer run, or a fresh start.
        if (
            hi - lo <= 2
            and (lo == 0 or 12 <= t[lo] - t[lo - 1] <= 120)
            and (hi == n or t[hi] - t[hi - 1] >= 12)
        ):
            continue
        if hi - lo > 12 or t[hi - 1] - t[lo] > 1200:
            continue
        inside = (
            lo > 0
            and hi < n
            and unique[lo - 1]
            and unique[hi]
            and t[hi] - t[lo - 1] <= 1200
        )
        for i in range(lo, hi):
            if venue.iat[i] in ("", "-"):
                continue
            nearby = [
                j for j in (prev[i], nxt[i]) if j >= 0 and abs(t[i] - t[j]) <= 1200
            ]
            if not nearby or len({out[j] for j in nearby}) > 1:
                continue
            if inside or any(
                abs(t[i] - t[j]) < 12 and d.Labels.iat[i] == d.Labels.iat[j]
                for j in nearby
            ):
                out[i] = out[nearby[0]]

    # Detach a tiny tail or lead-in across a long pause. Never erode the
    # main session below the seven-photo minimum, even with two loose ends.
    for sid, ix in d.groupby(out, sort=False).indices.items():
        if sid == "Noise" or len(ix) < 8 or not unique[ix].all():
            continue
        for cut in np.flatnonzero(np.diff(t[ix]) > 1800) + 1:
            part = ix[:cut] if 2 * cut < len(ix) else ix[cut:]
            if (len(part) <= 6 and t[ix[cut]] - t[ix[cut - 1]] > 3600) or (
                len(part) <= 2 and doc[part].any()
            ):
                out[part] = "Noise"
    # Guard both the document and tail edits on small stories.
    original = np.asarray(proposals)
    counts = pd.Series(out).value_counts()
    lost = (original != "Noise") & (out == "Noise")
    if lost.any():
        restore = pd.Series(original).map(counts).fillna(0).to_numpy() < 7
        out[lost & restore] = original[lost & restore]
    return out
