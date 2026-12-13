"""Build Intervals with separate grouping and highlight proposals."""

import argparse
from pathlib import Path

import build7
import build23
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_intervals.zip"
fit = build23.fit


def source():
    base = build23.source()
    extra = (
        Path(__file__)
        .with_name("intervals24.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def incidental_documents(", extra + "\n\ndef incidental_documents("),
        (
            "                story_ids = incidental_documents(ctx, story_ids)",
            """                proposals = incidental_documents(ctx, story_ids)
                story_ids = interval_groups(ctx, story_ids, proposals)""",
        ),
        (
            "            key_photo = highlighted(context[0], story_ids, self.choice_model)",
            '''            # Keep stable burst windows and budgets when membership changes.
            key_photo = highlighted(context[0], proposals, self.choice_model)
            key_photo[story_ids == NOISE_ID] = "-"''',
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
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="24")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="intervals"
            )
