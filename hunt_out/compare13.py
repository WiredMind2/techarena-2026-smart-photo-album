"""Check the ZIP and compare paired album results produced by the CV commands."""

import ast
import hashlib
import sys
import zipfile

import build7
import build13
import numpy as np
import pandas as pd
import train7


def archive(builder=build13):
    path = builder.ZIP
    with zipfile.ZipFile(path) as z:
        expected = {"solution_pipeline.py", f"pipeline_data/{build7.ARTIFACT}"}
        expected.update(f"pipeline_data/{name}" for name in build7.FILES)
        assert set(z.namelist()) == expected and len(z.namelist()) == len(expected)
        assert z.testzip() is None
        code = z.read("solution_pipeline.py")
        assert code == builder.source().encode("utf-8")
        # Training should have exported only arrays and sklearn components.
        raw = z.read(f"pipeline_data/{build7.ARTIFACT}")
        assert b"torch._utils" not in raw and b"torch.storage" not in raw
    deps = set()
    tree = ast.parse(code)
    imports = (ast.Import, ast.ImportFrom)
    allowed = sys.stdlib_module_names | {"numpy", "pandas", "sklearn"}
    for node in ast.walk(tree):
        if not isinstance(node, imports):
            continue
        if isinstance(node, ast.Import):
            names = {a.name.split(".")[0] for a in node.names}
        else:
            assert not node.level
            names = {node.module.split(".")[0]}
        assert names <= allowed | {"onnxruntime", "scipy"}
        if node in tree.body:
            assert names <= allowed
        deps.update(names)
    print(
        "ZIP verified",
        len(expected),
        "files",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    print("Runtime imports", sorted(deps))


def compare(tag, family):
    out = train7.ROOT / "eval_out" / "choice"
    if tag in ("latitude", "longitude", "quarter"):
        scores = (
            pd.read_csv(out / f"blocked13_{tag}.csv").set_index("album").sort_index()
        )
    else:
        cols = {}
        for n, name in [
            ("7", "context"),
            ("10", "sessions"),
            ("12b", "relations"),
            ("13", "sequence"),
        ]:
            s = (
                pd.read_csv(out / f"scores{n}_{tag}.csv")
                .set_index("album")
                .sort_index()
            )
            if "fold" not in cols:
                cols["fold"] = s.fold
            assert s.fold.equals(cols["fold"])
            cols[name] = 100 * s.total
        scores = pd.DataFrame(cols)
    assert scores.index.equals(family.index) and not scores.isna().any().any()
    print(tag, scores.drop(columns="fold").mean().round(4).to_dict())
    print("By style", scores.sequence.groupby(family).mean().round(3).to_dict())
    for baseline in ("context", "sessions", "relations"):
        delta = scores.sequence - scores[baseline]
        wins = int((delta > 1e-7).sum())
        losses = int((delta < -1e-7).sum())
        print(
            baseline,
            "mean gain",
            round(delta.mean(), 4),
            "wins/losses/ties",
            (wins, losses, len(scores) - wins - losses),
            "by fold",
            delta.groupby(scores.fold).mean().round(3).tolist(),
        )


if __name__ == "__main__":
    archive()
    # Family annotations are for reporting only. They do not enter any prediction.
    data, _ = train7.training_data(train7.albums())
    family = pd.Series(
        np.select([data.temp, data.unique], ["template", "unique"], "plain")
    )
    family = family.groupby(data.album).first()
    for tag in ("sorted", "rotated", "quarter", "latitude", "longitude"):
        compare(tag, family)
