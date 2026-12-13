"""Show what two past scores can and cannot identify about the next one.

Each hypothetical test distribution is a reweighting of the same 40 observed
album score profiles. No assumption here establishes the server's actual
composition or performance within each album style.
"""

import numpy as np
import pandas as pd
from audit27 import NAMES, TAGS
from scipy.optimize import linprog, root
from scipy.special import softmax
from transfer23 import OUT, SERVER


def scores(tag):
    return pd.DataFrame(
        {
            name: pd.read_csv(OUT / f"scores{v}_{tag}.csv").set_index("album").total
            * 100
            for v, name in NAMES.items()
        }
    ).sort_index()


def extremes(matrix, target, values, upper, tolerance):
    """Attain both endpoints, checking the original constraints for every witness."""
    n = len(values)
    if tolerance == 0:
        args = {"A_eq": np.vstack([np.ones(n), matrix.T]), "b_eq": np.r_[1.0, target]}
    else:
        args = {
            "A_eq": np.ones((1, n)),
            "b_eq": [1.0],
            "A_ub": np.vstack([matrix.T, -matrix.T]),
            "b_ub": np.r_[target, -target] + tolerance,
        }
    out = []
    for sign in (1, -1):
        fit = linprog(sign * values, bounds=(0, upper), method="highs", **args)
        if not fit.success:
            raise ValueError(fit.message)
        w = fit.x
        assert w.min() >= -1e-8 and w.max() <= upper + 1e-8
        np.testing.assert_allclose(w.sum(), 1, atol=1e-8)
        assert np.max(np.abs(w @ matrix - target)) < tolerance + 1e-7
        out.append(w)
    return np.array(out)


def report():
    full = [scores(tag) for tag in TAGS]
    avg = sum(full) / len(full)
    assert len(avg) == 40 and not avg.isna().any().any()
    for name, frame in zip((*TAGS, "album mean"), [*full, avg]):
        delta = frame.focus - frame.gestures
        print(
            name,
            "vs Gestures",
            round(float(delta.mean()), 6),
            "win/tie/loss",
            int((delta > 1e-8).sum()),
            int((delta.abs() <= 1e-8).sum()),
            int((delta < -1e-8).sum()),
        )
    anchor = avg[list(SERVER)].to_numpy()
    target = np.array(list(SERVER.values()))
    # An illustrative maximum-entropy weighting matching both past scores.
    # The stationary weights have an exponential form. Check the moment
    # equations directly and report the effective number of album profiles.
    centered = anchor - target
    solution = root(lambda b: softmax(centered @ b) @ centered, np.zeros(len(target)))
    assert solution.success
    weights = softmax(centered @ solution.x)
    np.testing.assert_allclose(weights @ anchor, target, atol=1e-7)
    print(
        "Maximum entropy",
        (weights @ avg).round(4).to_dict(),
        "effective profiles",
        round(1 / float(weights @ weights), 2),
    )
    for upper in (1.0, 0.1):
        for tol in (0.0, 0.05):
            intervals = {}
            for name, values in (
                ("score", avg.focus),
                ("gain over Gestures", avg.focus - avg.gestures),
                ("gain over Continuity", avg.focus - avg.continuity),
            ):
                witness = extremes(anchor, target, values.to_numpy(), upper, tol)
                intervals[name] = (witness @ values.to_numpy()).round(5).tolist()
                if name == "score" and upper == 0.1 and tol == 0:
                    weights = pd.DataFrame(
                        witness.T, index=avg.index, columns=["low", "high"]
                    )
                    weights.to_csv(OUT / "transfer27_witnesses.csv")
                    print("Attained scores at the two endpoints")
                    print((weights.T @ avg).round(5).to_string())
            print("Maximum album share", upper, "tolerance", tol, intervals)


if __name__ == "__main__":
    report()
