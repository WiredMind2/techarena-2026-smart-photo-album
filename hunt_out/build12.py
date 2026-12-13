"""Evaluate the pairwise scene selector and package the same standalone source."""

import argparse
from pathlib import Path

import build7
import build11
import cv7
import train7
from threadpoolctl import threadpool_limits

from hunt_out.expressive import train_expressive
from hunt_out.train12 import train_relations

ZIP = build7.ROOT / "submissions" / "submission_relations.zip"


def fit(albums):
    model = build11.fit(albums)
    data, _ = train7.training_data(albums)
    model["relations"] = train_relations(data, model["weights"])
    model["expressive"] = train_expressive(data)
    return model


def source():
    base = build11.source()
    extra = (
        Path(__file__)
        .with_name("relation12.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    extra += (
        "\n\n"
        + (
            Path(__file__)
            .with_name("expressive.py")
            .read_text("utf-8-sig")
            .split("# BEGIN EMBEDDED CODE\n")[1]
        )
    )
    offset = base.index("def rare_highlights(")
    start = base.index('    encoder, student = model["semantic"]', offset)
    end = base.index("    score = score - 0.5 * score.groupby(story)", start)
    base = (
        base[:start]
        + "    score = expressive_score(data, x, scene, model)\n"
        + base[end:]
    )
    for old, new in (
        ("def coverage_highlights(", extra + "\n\ndef coverage_highlights("),
        (
            "story_ids = filter_inserts(ctx, context_groups(ctx, story_ids, model), model)",
            """story_ids = filter_inserts(ctx, context_groups(ctx, story_ids, model), model)
                story_ids = incidental_documents(ctx, story_ids)""",
        ),
        (
            '                return any(ids[k] != "Noise" for k in scene)',
            """                if kind == "Dining Out" and len(scene) == 2:
                    start = scene[0]
                    if start > 0 and not 15 <= secs[start] - secs[start-1] <= 120:
                        if pois[start] not in ("", "-") and any(
                            ids[k] != "Noise" and pois[k] == pois[start] for k in block
                        ):
                            return True
                return any(ids[k] != "Noise" for k in scene)""",
        ),
        (
            "    prob[later] *= 0.25",
            """    prob[later] *= 0.25
    if model.get("relations"):
        prob[later] = 0.60 * prob[later] + 0.40 * compare_scenes(t, model["relations"])""",
        ),
        (
            "    keep = ((scores >= 0.42) | (order <= np.ceil(t.length / 20))) & (order <= 15)",
            """    keep = ((scores >= 0.455) | (order <= np.ceil(t.length / 20))) & (order <= t.goal7)""",
        ),
    ):
        assert base.count(old) == 1, old
        base = base.replace(old, new)
    compile(base, "solution_pipeline.py", "exec")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["sorted", "rotated"])
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            cv7.run(args.cv == "rotated", source=source, fit_choice=fit, version="12b")
        else:
            build7.build(
                fit(train7.albums()), output=ZIP, script=source(), label="relations"
            )
