"""Build Spacing. Preserve subject diversity at the floor and space out portraits."""

import argparse
from pathlib import Path

import build7
import build22
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_spacing.zip"
fit = build22.fit


def source():
    base = build22.source()
    extra = (
        Path(__file__)
        .with_name("spacing23.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def rare_highlights(", extra + "\n\ndef rare_highlights("),
        (
            "    keep = (rank == 0) | ((rank < 15) & (t.score >= 0.25 * local_cut + 0.75 * global_cut))",
            """    margin = t.score - (0.25 * local_cut + 0.75 * global_cut)
    pressure = portrait_pressure(t, data.Labels, margin)
    keep = (rank == 0) | ((rank < 15) & (margin >= 0.30 * pressure))""",
        ),
        (
            "        if score < -1 or len(selected) >= goal:",
            """        # Relax the score cutoff before relaxing the subject limits.
        if len(selected) >= goal or (score < -1 and len(selected) >= (size + 19) // 20):""",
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
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="23")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="spacing"
            )
