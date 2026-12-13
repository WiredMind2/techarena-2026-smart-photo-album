"""Train, evaluate and package the Variety selector."""

import argparse
from pathlib import Path

import build7
import build11
import build15
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.expressive import train_expressive
from hunt_out.variety18 import refine_weights

ZIP = build7.ROOT / "submissions" / "submission_variety.zip"


def fit(albums, *, initialize=None):
    model = build11.fit(albums)
    # Retain the segmentation, type and rare-caption components. The ordinary
    # selector no longer needs the stack trained by the earlier builders.
    for name in ("roles", "layer", "joined", "sequence"):
        del model[name]
    data, _ = train7.training_data(albums)
    model["expressive"] = train_expressive(data)
    weights = model["weights"]
    if initialize is not None:
        weights = initialize(weights)
    model["weights"] = refine_weights(data, weights)
    return model


def source():
    base = build15.source()
    extra = (
        Path(__file__)
        .with_name("variety18.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    # Keep Adaptive's preprocessing and distinct-title path. Remove the
    # superseded scene models and their feature builders from the archive.
    for first, after, new in (
        ("scene_pool", "burst_features", ""),
        ("subject_context", "caption_shape", ""),
        ("roles8", "expressive_features", ""),
        ("conditional_head", "moment_cues", ""),
        ("coverage_highlights", "session_styles", extra + "\n\n"),
    ):
        left, right = "def " + first + "(", "def " + after + "("
        assert base.count(left) == base.count(right) == 1
        start = base.index(left)
        end = base.index(right, start)
        base = base[:start] + new + base[end:]
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["sorted", "rotated"])
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="18")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="variety"
            )
