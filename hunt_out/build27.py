"""Fit and package Focus. Start from the frozen Continuity weight estimator."""

import argparse
from pathlib import Path

import build7
import build26
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.focus27 import choose_limits, profile

ZIP = build7.ROOT / "submissions" / "submission_focus.zip"


def source():
    base = build26.source()
    extra = (
        Path(__file__)
        .with_name("focus27.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    # Both the trainer and the packaged entry point call the same scene helpers.
    extra = (
        extra.rstrip()
        + """


def coverage_highlights(d, ids, model):
    flags = np.full(len(d), "-", dtype=object)
    for rows, frames in ordinary_frames(d, ids, model):
        flags[select_frames(frames, len(rows), model["limits"])] = "Y"
    return flags
"""
    )
    for old, new in (
        (
            "def select_frames(frames, size):",
            "def select_frames(frames, size, limits):",
        ),
        (
            "    for score, position, title, text in frames:",
            "    for score, position, title, subject in frames:",
        ),
        (
            """        subject = frame_subject(text)
        cap = _FRAME_SUBJECTS[subject][0] if subject >= 0 else 2""",
            "        cap = limits[subject]",
        ),
        (
            """def coverage_highlights(d, ids, model):
    data = d.assign(story=np.asarray(ids))
    flags = np.full(len(d), "-", dtype=object)""",
            """def ordinary_frames(d, ids, model):
    data = d.assign(story=np.asarray(ids))""",
        ),
        (
            """        flags[select_frames(frames, len(rows))] = "Y"
    return flags""",
            """        yield rows, [(v, i, title, 1 + frame_subject(txt)) for v, i, title, txt in frames]""",
        ),
        ("def gesture_frames(", extra + "\n\ndef gesture_frames("),
        (
            "    adjusted = score.loc[candidates.index] + 2.0 * evidence",
            """    adjusted = score.loc[candidates.index] + 2.0 * evidence
    adjusted += pose_correction(rows.title, gist, pose, defect)""",
        ),
    ):
        assert base.count(old) == 1, old
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


def fit(albums):
    model = build26.fit(albums)
    data, _ = train7.training_data(albums)
    ordinary = data.loc[~data.unique].reset_index(drop=True)
    module = cv7.implementation(source).process_album.__globals__
    _, scores = profile(ordinary, model["weights"], module)
    model["limits"] = choose_limits(module, scores)
    print("Learned subject limits", model["limits"], flush=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="27")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="focus"
            )
