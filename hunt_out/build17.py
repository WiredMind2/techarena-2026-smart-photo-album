"""Package the subject selector with calibrated ranking and repetition limits."""

import argparse
from pathlib import Path

import build7
import build16
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.calibration17 import calibrate

ZIP = build7.ROOT / "submissions" / "submission_balance.zip"


def fit(albums):
    model = build16.fit(albums)
    data, _ = train7.training_data(albums)
    return calibrate(model, data, train7.TERMS)


def source():
    base = build16.source()
    extra = (
        Path(__file__)
        .with_name("calibration17.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    select = "    keep = ((scores >= cutoff) | (order <= np.ceil(t.length / 20))) & (order <= t.goal7)"
    for old, new in (
        ("def coverage_highlights(", extra + "\n\ndef coverage_highlights("),
        (
            select,
            select
            + '\n    keep = diversify_repeats(t, prob, keep, model.get("repeat_limits"))',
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
            import validate16

            validate16.blocked("paired", balance=True)
        elif args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="17")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="balance"
            )
