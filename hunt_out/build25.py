"""Build Gestures. Keep Intervals' stories, burst selection and trained models."""

import argparse
from pathlib import Path

import build7
import build24
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_gestures.zip"
fit = build24.fit


def source():
    base = build24.source()
    extra = (
        Path(__file__)
        .with_name("gestures25.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def rare_highlights(", extra + "\n\ndef rare_highlights("),
        (
            """    flags[t.index[keep]] = "Y"
    return flags


def highlighted(""",
            """    flags[gesture_frames(data, score, scene, t.scene[keep])] = "Y"
    return flags


def highlighted(""",
        ),
    ):
        assert base.count(old) == 1, old
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="25")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="gestures"
            )
