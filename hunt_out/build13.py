"""Evaluate the conditional selector and package the same standalone source."""

import argparse
from pathlib import Path

import build7
import build12
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.train12 import train_relations

ZIP = build7.ROOT / "submissions" / "submission_sequence.zip"


def fit(albums):
    model = build12.fit(albums)
    data, _ = train7.training_data(albums)
    model["conditional"] = train_relations(
        data,
        model["weights"],
        seeds=range(3),
        checkpoints=(46, 66, 91),
        conditional=True,
    )
    return model


def source():
    base = build12.source()
    extra = (
        Path(__file__)
        .with_name("conditional13.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def coverage_highlights(", extra + "\n\ndef coverage_highlights("),
        (
            "return ~found & (keep | (near < 1200))",
            "return ~found & (keep | (near < 1200) | campsite_interiors(d, keep & ~found))",
        ),
        (
            "return venue_type(max(p, key=p.get), titles, gists, labels, cats)",
            """result = venue_type(max(p, key=p.get), titles, gists, labels, cats)
    return seasonal_activity(result, titles, gists, labels, cats)""",
        ),
        (
            "    scores = t.rank7.copy().astype(float)",
            """    if model.get("conditional"):
        prob[later] = 0.60 * prob[later] + 0.40 * conditional_choices(t, model["conditional"])
    scores = t.rank7.copy().astype(float)""",
        ),
    ):
        assert base.count(old) == 1, old
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["sorted", "rotated", "paired"])
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.cv == "paired":
            import paired9

            paired9.run(source=source, fit_choice=fit, version="13", label="sequence")
        elif args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="13")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="sequence"
            )
