"""Apply the within-burst consensus adjustment to Variety's distinct-title branch."""

import argparse
from pathlib import Path

import build7
import build18
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_consensus.zip"


def source():
    base = build18.source()
    extra = (
        Path(__file__)
        .with_name("consensus19.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    anchor = "    score = burst_adjustment(data.loc[x.index], score, scene)"
    for old, new in (
        ("def rare_highlights(", extra + "\n\ndef rare_highlights("),
        (
            anchor,
            anchor
            + "\n    score = score + 0.25 * burst_consensus(data.loc[x.index], scene)",
        ),
    ):
        assert base.count(old) == 1
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(
                args.cv == "rotated",
                source=source,
                fit_choice=build18.fit,
                version="19",
            )
        else:
            build7.build(
                build18.fit(train7.albums()),
                output=ZIP,
                script=source(),
                label="consensus",
            )
