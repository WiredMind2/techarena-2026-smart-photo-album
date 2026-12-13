"""Build and evaluate Moments with the same training procedure as Consensus."""

import argparse
from pathlib import Path

import build7
import build18
import build19
import cv7
import train7
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_moments.zip"


def source():
    base = build19.source()
    extra = (
        Path(__file__)
        .with_name("moments20.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    for old, new in (
        ("def rare_highlights(", extra + "\n\ndef rare_highlights("),
        (
            '    score = score - 0.5 * score.groupby(story).transform("mean")',
            (
                "    score = moment_support(data.loc[x.index], score, scene)\n"
                '    score = score - 0.75 * score.groupby(story).transform("mean")'
            ),
        ),
        (
            "t.score >= 0.4 * local_cut + 0.6 * global_cut",
            "t.score >= 0.25 * local_cut + 0.75 * global_cut",
        ),
        (
            "                g.timestamp.iloc[0][5:10],\n            )\n        )",
            '''                g.timestamp.iloc[0][5:10],
            )
        )
        if g.unique.iat[0] and out[sid] == "Dining Out" and festive_meal(g):
            out[sid] = "Traditional Festival Celebration"''',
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
            cv7.run(
                args.cv == "rotated",
                source=source,
                fit_choice=build18.fit,
                version="20",
            )
        else:
            build7.build(
                build18.fit(train7.albums()),
                output=ZIP,
                script=source(),
                label="moments",
            )
