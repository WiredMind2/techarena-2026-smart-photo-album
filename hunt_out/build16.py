"""Build and evaluate the subject-count selector on top of adaptive."""

import argparse
from pathlib import Path

import build7
import build14
import build15
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.subjects16 import train_subjects

ZIP = build7.ROOT / "submissions" / "submission_subjects.zip"


def fit(albums):
    model = build14.fit(albums)
    data, _ = train7.training_data(albums)
    model["subjects"] = train_subjects(data, model["weights"])
    return model


def source():
    base = build15.source()
    extra = (
        Path(__file__)
        .with_name("subjects16.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def coverage_highlights(", extra + "\n\ndef coverage_highlights("),
        (
            "    scores = t.rank7.copy().astype(float)",
            """    if model.get("subjects"):
        prob[later] = 0.70 * prob[later] + 0.30 * subject_choices(t, model["subjects"])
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

            paired9.run(source=source, fit_choice=fit, version="16", label="subjects")
        elif args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="16")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="subjects"
            )
