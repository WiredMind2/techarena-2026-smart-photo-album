"""Simple generic rules for unique-style albums (bologna, krakow): burst grouping by time gap, first-shot
preference, person bonus, on top of the integer weights. Reported per album (each is the other's check)."""
from div import *

w = np.round(np.load(OUT / 'coefboth.npy') / 1.07)
S0 = A @ w
person = d.tag.isin(["Human", "Humans"]).to_numpy().astype(float)
U = d.album.isin(["bologna", "krakow"])


def bursts(gap):
    st = d.pred_story
    same = (d.dt < gap) | d.title.eq(d.title.shift())
    return (~same | d.album.ne(d.album.shift()) | st.ne(st.shift())).cumsum()


def q(name, flags):
    y = dice(d, flags)
    v = y[y.index.isin(["bologna", "krakow"])]
    print(f"{name:44} bologna {v['bologna']:.1f} krakow {v['krakow']:.1f} mean {v.mean():.2f}")


for gap in [30, 60, 120]:
    g = bursts(gap)
    first = (d.groupby(g).cumcount().to_numpy() == 0).astype(float)
    for pb in [0, 1, 2, 4]:
        for fb in [0, 1, 2]:
            for ws_ in [1, 0]:
                s = ws_ * S0 + pb * person + fb * first
                q(f"gap<{gap} person+{pb} first+{fb} weights={ws_}", predict(s, g, reverse=True))
