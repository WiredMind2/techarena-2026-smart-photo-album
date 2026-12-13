"""Sensitivity of the held-out integer selector to the time-gap rule and the later-shot bonus."""
from div import *

ws = pickle.load(open(OUT / 'cv_heur_w.pkl', 'rb'))
fold = d.fold.to_numpy()
wall = np.round(np.load(OUT / 'coefboth.npy') / 1.07)
for r in [0, 30, 46, 60, 90]:
    gp = groups(d, False, r)
    later = (d.groupby(gp).cumcount().to_numpy() > 0)
    for bonus in [0, .5]:
        flags = np.zeros(len(d), bool)
        for f in range(5):
            flags |= predict(A @ np.round(ws[f] / 1.07) + bonus * later, gp) & (fold == f)
        quality(f'CV r={r} b={bonus}', flags)
    if r == 46:
        quality('all-data fit rounded (in-sample)', predict(A @ wall + .5 * later, gp))
        quality('hand (in-sample)', predict(A @ coefs(cs) + .5 * later, gp))
