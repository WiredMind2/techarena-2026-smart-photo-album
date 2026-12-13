"""Train and package the selector that estimates subject coverage."""

import argparse
from pathlib import Path

import build7
import build13
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.topics14 import train_topics

ZIP = build7.ROOT / "submissions" / "submission_topics.zip"


def fit(albums):
    model = build13.fit(albums)
    data, _ = train7.training_data(albums)
    model["topics"] = train_topics(data, model["weights"])
    return model


def source():
    base = build13.source()
    extra = "\n\n".join(
        Path(__file__)
        .with_name(filename)
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
        for filename in ["topics14.py", "bursts14.py"]
    )
    for old, new in (
        ("def coverage_highlights(", extra + "\n\ndef coverage_highlights("),
        (
            "    score = expressive_score(data, x, scene, model)",
            """    score = expressive_score(data, x, scene, model)
    score = burst_adjustment(data.loc[x.index], score, scene)""",
        ),
        (
            "    scores = t.rank7.copy().astype(float)",
            """    cutoff = 0.455
    if model.get("topics"):
        prob[later] = 0.70 * prob[later] + 0.30 * topic_choices(t, model["topics"])
        cutoff = np.where(t.temp, 0.49, 0.42)
    scores = t.rank7.copy().astype(float)""",
        ),
        ("(scores >= 0.455)", "(scores >= cutoff)"),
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

            paired9.run(source=source, fit_choice=fit, version="14", label="topics")
        elif args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="14")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="topics"
            )
