"""Clause-level features: every ', '-separated gist clause (entity spans normalized) and the title prefix.

Same CV harness as cv_heur.py: pairwise fit on 4 folds (fit.fit), scored on the 5th with predicted stories,
predicted quota, later-shot bonus. Arms: terms only (baseline), clauses only, terms + clauses.
"""
from div import *
from scipy import sparse as sp_

ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")


def clause_list(gist, title):
    g = ENT.sub(lambda m: "<" + m.group(1) + ">", gist.lower()).rstrip(". ")
    parts = [p.strip() for p in g.split(", ") if p.strip()]
    out = ["c:" + p for p in parts]
    out += ["first:" + parts[0] if parts else "first:"]
    out += ["last:" + parts[-1] if parts else "last:"]
    m = re.match(r"^(second shot|tilted view|close view|wider view|blurred view) of ", title.lower())
    out.append("prefix:" + (m.group(1) if m else "none"))
    return out


lists = [clause_list(g, t) for g, t in zip(d.gist, d.title)]
counts = pd.Series([c for l in lists for c in set(l)]).value_counts()
vocab = {c: i for i, c in enumerate(counts[counts >= 20].index)}
rows, cols = [], []
for i, l in enumerate(lists):
    for c in set(l):
        j = vocab.get(c)
        if j is not None:
            rows.append(i); cols.append(j)
C = sp_.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(d), len(vocab)))
print("clause vocab", len(vocab), "nnz/row", round(C.nnz / len(d), 2), flush=True)

gp = groups(d, False)
later = (d.groupby(gp).cumcount().to_numpy() > 0)
fold = d.fold.to_numpy()
arms = {"terms": A, "clauses": C, "terms+clauses": sp_.hstack([A, C]).tocsr()}
pairs_ = pairs(x, d.g)
for name, X in arms.items():
    for scale_name, tf in [("round/1.07", lambda w: np.round(w / 1.07)), ("round/0.6", lambda w: np.round(w / .6)), ("cont", lambda w: w)]:
        flags = np.zeros(len(d), bool)
        for f in range(5):
            m = (d.fold.to_numpy()[pairs_[0]] != f)
            w = fit(*pairs_, mask=m, X=X)
            flags |= predict(X @ tf(w) + .5 * later, gp) & (fold == f)
        quality(f"CV {name:14} {scale_name}", flags)
        if scale_name == "round/1.07":
            pass
