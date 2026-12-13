"""Package the topic selector with album-local caption style detection."""

import argparse
from pathlib import Path

import build7
import build14
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_adaptive.zip"


def source():
    base = build14.source()
    extra = (
        Path(__file__)
        .with_name("authored15.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def mixed_sections(d):", extra + "\n\ndef mixed_sections(d):"),
        (
            "            Caption=captions,",
            "            Caption=[ranking_caption(s, c) for s, c in zip(captions, parsed)],",
        ),
        (
            '    d["temp"] = templated',
            """    if not templated and not unique and expressive_style(d, mobile):
        unique = True
    d["temp"] = templated""",
        ),
        (
            "return remove_gym_outliers(d, coverage_groups(d, ids, model), model)",
            "return remove_gym_outliers(d, authored_groups(d, ids, model), model)",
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

            paired9.run(
                source=source, fit_choice=build14.fit, version="15", label="adaptive"
            )
        elif args.cv:
            cv7.run(
                args.cv == "rotated",
                source=source,
                fit_choice=build14.fit,
                version="15",
            )
        else:
            build7.build(
                build14.fit(train7.albums()),
                output=ZIP,
                script=source(),
                label="adaptive",
            )
