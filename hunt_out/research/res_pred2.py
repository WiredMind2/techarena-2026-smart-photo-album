"""Variants of the long-story layer: skip 'unique' albums; per-fold threshold chosen on the training folds."""
from div import *

t, z, pp = pickle.load(open(OUT / 'res_pred.pkl', 'rb'))
base = (t.r < t.goal)
def flags(sel): return d.index.isin(t[sel].index)
def layer(thr, fams=('plain', 'template')):
    on = t.fam.isin(fams) & (t.goal >= 4)
    return (base & ~on) | (on & ((t.r < 3) | (pp > thr)))
for thr in [.4, .45, .5]:
    quality(f'skip-unique thr {thr}', flags(layer(thr)))
# nested: pick thr on the 4 training folds, apply to the held-out one
fold_of = d.groupby('album').fold.first()
out = np.zeros(len(d), bool)
for f in range(5):
    best, bt = -1, None
    for thr in np.arange(.3, .61, .05):
        fl = flags(layer(thr))
        y = dice(d, fl); s = y[fold_of[y.index] != f].mean()
        if s > best: best, bt = s, thr
    print('fold', f, 'thr', round(bt, 2), flush=True)
    out |= flags(layer(bt)) & (d.fold.to_numpy() == f)
quality('nested-threshold layer', out)
