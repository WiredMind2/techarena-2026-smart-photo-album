"""Exercise caption routing on every cross-style pair within each held-out fold."""

import itertools
from types import ModuleType

import build10
import numpy as np
import pandas as pd
import train7
from train_choice import variants

from hunt_out import serving9


def portions(frame, count):
    # Keep event blocks intact even when the two sources are interleaved.
    block = frame.ts.diff().gt(7200).cumsum().to_numpy()
    split = np.linspace(0, block[-1] + 1, count + 1, dtype=int)
    breaks = np.searchsorted(block, split)
    return [frame.iloc[i:j] for i, j in itertools.pairwise(breaks)]


def join(parts):
    elapsed = 0
    rows = []
    for part in parts:
        if part.empty:
            continue
        times = part.ts - part.ts.iloc[0] + elapsed
        rows.append(part.assign(ts=times))
        elapsed = times.iat[-1] + 8 * 3600
    return pd.concat(rows, ignore_index=True)


def run():
    module = ModuleType("session_candidate")
    module.__file__ = str(train7.ROOT / "eval_out" / "solution_pipeline.py")
    exec(compile(build10.source(), module.__file__, "exec"), vars(module))  # noqa: S102
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    results = []
    for fold, held in enumerate(np.array_split(np.arange(len(albums)), 5)):
        suffixes = variants(data[~data.album.isin(held)])
        groups = [[], []]
        for i in held:
            x = data[data.album == i].copy().reset_index(drop=True)
            x["var"] = x.gist.str.rsplit(", ", n=1).str[-1].isin(suffixes)
            x["temp"] = x["var"].mean() > 0.1
            assert module.mixed_sections(x) is None
            groups[int(x.temp.iat[0])].append(x)
        for a, b in itertools.product(*groups):
            for parts in (1, 4):
                left = portions(a, parts)
                right = portions(b, parts)
                for first, second in ((left, right), (right, left)):
                    frame = join(itertools.chain.from_iterable(zip(first, second)))
                    expected = frame.temp.to_numpy()
                    active = frame.story.ne("Noise").to_numpy()
                    # Only inference fields are visible to the tested detectors.
                    x = frame[["title", "gist", "ts", "var"]]
                    result = {
                        "fold": fold,
                        "parts": parts,
                        "first": int(expected[0]),
                        "rows": len(x),
                    }
                    for name, detect in [
                        ("mixed", serving9.mixed_sections),
                        ("sessions", module.mixed_sections),
                    ]:
                        mask = detect(x)
                        assert mask is not None
                        result[name] = 100 * (mask == expected).mean()
                        result[name + "_missed"] = int(
                            ((mask != expected) & active).sum()
                        )
                    results.append(result)
    stats = pd.DataFrame(results)
    print("Original albums triggering a split: 0 / 40")
    print(stats.groupby("parts")[["mixed", "sessions"]].mean().round(4))
    print(stats.groupby("parts")[["rows", "mixed_missed", "sessions_missed"]].sum())
    print("Cases", len(stats), "worse", int((stats.sessions < stats.mixed).sum()))
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "stress10.csv", index=False)


if __name__ == "__main__":
    run()
