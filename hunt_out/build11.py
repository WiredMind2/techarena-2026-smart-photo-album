"""Build or evaluate the activity-aware candidate."""

import argparse
from pathlib import Path

import build7
import build10
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.venue11 import caption_shapes

ZIP = build7.ROOT / "submissions" / "submission_activities.zip"


def fit(albums):
    model = build10.fit(albums)
    data, _ = train7.training_data(albums)
    model["caption_shapes"] = caption_shapes(data)
    return model


def source():
    base = build10.source()
    extra = (
        Path(__file__)
        .with_name("venue11.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    old_filter = """        blocks = []
        for i in range(n):
            if ids[i] == "Noise":
                continue
            if not unique and (variant[i] or (rare and typical[i])):
                continue"""
    for old, new in (
        ("def coverage_groups(", extra + "\n\ndef coverage_groups("),
        (
            '        place = model["places"].get(d["loc"].iat[first]) if d.temp.iat[first] else None',
            """        if str(sid).endswith("_meal"):
            out[sid] = "Dining Out"
            continue
        place = model["places"].get(d["loc"].iat[first]) if d.temp.iat[first] else None""",
        ),
        (
            old_filter,
            """        content = event_content(d, ids, model, unique, typical, rare)
        blocks = []
        for i in range(n):
            if not content[i]:
                continue""",
        ),
        (
            "return result if groups else ids",
            "return separate_activities(d, result) if groups else ids",
        ),
        (
            "return max(p, key=p.get)",
            "return venue_type(max(p, key=p.get), titles, gists, labels, cats)",
        ),
    ):
        assert base.count(old) == 1, (old, base.count(old))
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["sorted", "rotated"])
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="11")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="activities"
            )
