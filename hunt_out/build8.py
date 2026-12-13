"""Package the last-slot candidate separately from the scored 58550 ZIP."""

import ast
from pathlib import Path

import build7
import train8
from threadpoolctl import threadpool_limits

ZIP = build7.ROOT / "submissions" / "submission_coverage.zip"


def source():
    base = build7.source()
    # Use the exact preceding implementation for the distinct-title branch.
    # Replace the grouping entry point and remove its obsolete helper.
    remove = {"context_groups", "separate"}
    lines = base.splitlines(keepends=True)
    for f in ast.parse(base).body:
        if isinstance(f, ast.FunctionDef) and f.name in remove:
            remove.remove(f.name)
            lines[f.lineno - 1 : f.end_lineno] = [""] * (f.end_lineno - f.lineno + 1)
    assert not remove
    base = "".join(lines)
    assert base.count("def highlighted(") == 1
    base = base.replace("def highlighted(", "def basic_highlights(")
    code = (
        Path(__file__)
        .with_name("serving8.py")
        .read_text("utf-8-sig")
        .split("# BEGIN EMBEDDED CODE\n")[1]
    )
    marker = "class SolutionPipeline:"
    assert base.count(marker) == 1
    src = base.replace(marker, code + "\n\n" + marker)
    compile(src, "solution_pipeline.py", "exec")
    return src


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build7.build(
            train8.fit(build7.train7.albums()),
            output=ZIP,
            script=source(),
            label="coverage",
        )
