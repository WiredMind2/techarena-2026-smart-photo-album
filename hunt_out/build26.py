"""Build Continuity with a shared selector for caption fitting and inference."""

import argparse
from pathlib import Path

import build7
import build25
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.continuity26 import refit

ZIP = build7.ROOT / "submissions" / "submission_continuity.zip"


def source():
    base = build25.source()
    extra = (
        Path(__file__)
        .with_name("continuity26.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    left, right = "def frame_starts(", "def select_frames("
    assert base.count(left) == base.count(right) == 1
    script = base[: base.index(left)] + extra + "\n\n" + base[base.index(right) :]
    compile(script, "solution_pipeline.py", "exec")
    return script


def fit(albums):
    model = build25.fit(albums)
    data, _ = train7.training_data(albums)
    selector = cv7.implementation(source).process_album.__globals__[
        "coverage_highlights"
    ]
    model["weights"] = refit(data, model["weights"], selector)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="26")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="continuity"
            )
