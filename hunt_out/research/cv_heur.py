"""Held-out check of the integer-weight selector: weights refit on 4 folds, scored on the 5th."""
from div import *

gp = groups(d, False)
later = (d.groupby(gp).cumcount().to_numpy() > 0)
print('folds', d.groupby('album').fold.first().value_counts().to_dict(), flush=True)
quality('base(old)', d.old)
quality('hand-weights in-sample', predict(A @ coefs(cs) + .5 * later, gp))

ws = {}
for f in range(5):
    y = x[x.fold != f]
    ws[f] = fit(*pairs(y, d.g))
    print('fold', f, 'top', {t: round(float(v), 1) for t, v in sorted(zip(terms, ws[f]), key=lambda a: -abs(a[1]))[:8]}, flush=True)
pickle.dump(ws, open(OUT / 'cv_heur_w.pkl', 'wb'))

fold = d.fold.to_numpy()
for name, transform, bonus in [('cont', lambda w: w, .0), ('cont+b', lambda w: w, .5),
                               ('round', lambda w: np.round(w / 1.07), .5),
                               ('round/0.8', lambda w: np.round(w / .8), .5),
                               ('round/1.5', lambda w: np.round(w / 1.5), .5)]:
    flags = np.zeros(len(d), bool)
    for f in range(5):
        s = A @ transform(ws[f]) + bonus * later
        fl = predict(s, gp)
        flags |= fl & (fold == f)
    quality('CV ' + name, flags)
