"""Local scores of simple structural selection rules (predicted stories, pk quota), as reference points for
possible server probes."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
sys.path.insert(0, str(HUNT.parent / "eval_out" / "choice"))
from div import *  # noqa: E402,F403

gp = groups(d, False)
d["pg2"] = gp
later = d.groupby(gp).cumcount().to_numpy() > 0
w = np.round(np.load(OUT / "coefboth.npy") / 1.07)
S = A @ w + .5 * later
size = d.groupby(gp).idx.transform("size").to_numpy()
last = (d.groupby(gp).cumcount(ascending=False).to_numpy() == 0)
first = (d.groupby(gp).cumcount().to_numpy() == 0)
quality("integer selector (shipped v2 logic)", predict(S, gp))
quality("largest scenes, last shot", predict(size + 0.01 * last, gp))
quality("largest scenes, best shot by integer score", predict(size * 100 + S, gp))
quality("largest scenes, first shot", predict(size + 0.01 * first, gp))
quality("first scenes of the story, best shot", predict(-d.groupby(['album', 'pred_story']).cumcount().to_numpy() * 0 - gp.to_numpy() * 1.0 + 0.0001 * S, gp))
quality("integer score, ties -> larger scene", predict(S + 0.01 * np.log(size), gp))
