"""Build and evaluate Framing with the same fitted models as Occasions."""

import argparse
from pathlib import Path

import build7
import build21
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_framing.zip"
fit = build21.fit


def source():
    base = build21.source()
    extra = (
        Path(__file__)
        .with_name("framing22.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    first, after = "# Each distinct cue gets one vote.", "def session_styles("
    assert base.count(first) == base.count(after) == 1
    start = base.index(first)
    end = base.index(after, start)
    assert "def coverage_highlights(" in base[start:end]
    base = base[:start] + extra + "\n\n" + base[end:]
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="22")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="framing"
            )
