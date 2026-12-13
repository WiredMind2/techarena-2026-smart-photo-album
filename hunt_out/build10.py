"""Train, cross-validate and package the session-aware selector."""

import argparse
from pathlib import Path

import build7
import build9
import cv7
import train7
import train9
from threadpoolctl import threadpool_limits

from hunt_out.sessions import session_support

ZIP = build7.ROOT / "submissions" / "submission_sessions.zip"


def fit(albums):
    model = train9.fit(albums)
    data, _ = train7.training_data(albums)
    model["session_support"] = session_support(data)
    return model


def source():
    base = build9.source()
    extra = (
        Path(__file__)
        .with_name("sessions.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def mixed_sections(d):", extra + "\n\ndef mixed_sections(d):"),
        (
            "return ((h > 0.50) & (v > 0.16)).to_numpy()",
            "return session_styles(d.ts, size, h, v)",
        ),
        (
            "story_ids = context_groups(ctx, story_ids, model)",
            "story_ids = filter_inserts(ctx, context_groups(ctx, story_ids, model), model)",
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

            paired9.run(source=source, fit_choice=fit, version="10", label="sessions")
        elif args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="10")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="sessions"
            )
