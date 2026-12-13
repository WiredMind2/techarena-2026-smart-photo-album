"""Build the mixed-style candidate or evaluate that same source by album."""

import argparse
from pathlib import Path

import build7
import build8
import cv7
import train9
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_mixed.zip"


def source():
    base = build8.source()
    code = (
        Path(__file__)
        .with_name("serving9.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def context_groups(", "def coverage_groups("),
        ("def highlighted(", "def coverage_highlights("),
        ("class SolutionPipeline:", code + "\n\nclass SolutionPipeline:"),
    ):
        assert base.count(old) == 1
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["sorted", "rotated"])
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(
                args.cv == "rotated", source=source, fit_choice=train9.fit, version="9"
            )
        else:
            build7.build(
                train9.fit(build7.train7.albums()),
                output=ZIP,
                script=source(),
                label="mixed",
            )
