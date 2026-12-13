"""Unique-style albums: scene grouping and first-vs-later preference, with the integer weights."""
from div import *

w = np.round(np.load(OUT / 'coefboth.npy') / 1.07)
S = A @ w
uni = d.fam.eq('unique').to_numpy()


def grp(rule, r=46):
    st = d.pred_story
    if rule == 'title':
        same = d.title.eq(d.title.shift())
    elif rule == 'dt':
        same = d.title.eq(d.title.shift()) | (d.dt < r)
    elif rule == 'none':
        same = pd.Series(False, index=d.index)
    elif rule == 'entity':   # same main entity text as the previous row
        same = d.entity.eq(d.entity.shift()) | d.title.eq(d.title.shift())
    return (~same | d.album.ne(d.album.shift()) | st.ne(st.shift())).cumsum()


def q(name, flags):
    y = dice(d, flags)
    print(name, {a: round(v, 1) for a, v in y[y.index.isin(['bologna', 'krakow'])].items()}, round(y[y.index.isin(['bologna', 'krakow'])].mean(), 2))


for rule in ['title', 'dt', 'entity', 'none']:
    g = grp(rule)
    first = (d.groupby(g).cumcount().to_numpy() == 0)
    later = ~first
    for name, bonus in [('later+.5', .5 * later), ('first+.5', .5 * first), ('first+1.5', 1.5 * first), ('first+3', 3 * first), ('none', 0 * first)]:
        for rev in [False, True]:
            q(f'{rule:6} {name:9} tie-late={rev}', predict(S + bonus, g, reverse=not rev))
