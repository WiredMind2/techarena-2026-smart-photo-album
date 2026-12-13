"""Long-story layer on PREDICTED stories and quota: keep the top 3 ranked scenes, let an OOF
classifier decide the rest (res.py measured the same idea on true stories)."""
from div import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

w = np.round(np.load(OUT / 'coefboth.npy') / 1.07)
gp = groups(d, False)
later = d.groupby(gp).cumcount().to_numpy() > 0
score = A @ w + .5 * later


def frame():
    u = d[d.pred_story != 'Noise'].copy()
    u['grp'] = gp[u.index]; u['v'] = score[u.index]
    u['psid'] = u.groupby(['album', 'pred_story']).ngroup()
    u['pseq'] = u.groupby('psid').cumcount(); u['pn'] = u.groupby('psid').idx.transform('size')
    e = u.groupby('grp')
    u['idx0'] = e.cumcount(); u['j0'] = e.cumcount(ascending=False); u['len0'] = u.idx0 + u.j0 + 1
    u['cnt'] = u.groupby('psid').grp.transform('nunique')
    for col in ['v', 'dt', 'ndt', 'ts']:
        for m in ['first', 'last', 'min', 'max', 'mean']:
            u[col + '_' + m] = e[col].transform(m)
    t = u.sort_values(['v', 'idx'], ascending=[False, False]).drop_duplicates('grp')
    t = t.sort_values(['psid', 'v', 'idx'], ascending=[True, False, True]).drop_duplicates(['psid', 'title']).copy()
    t['goal'] = t.pk; t['r'] = t.groupby('psid').cumcount(); t['avail'] = t.groupby('psid').r.transform('size')
    z = t[['len0', 'pn', 'r', 'goal', 'avail', 'cnt', 'idx0', 'j0', 'v', 'pseq', 'dt', 'ndt', 'temp']
          + [c for c in t if c[:2] in ('v_', 'dt', 'nd', 'ts') and '_' in c]].copy()
    z['diff'] = t.r - t.goal; z['pos'] = t.pseq / t.pn; z['frac'] = t.r / t.avail; z['reduc'] = t.avail - t.goal
    z['begin'] = t.ts - t.ts_first; z['elapsed'] = t.ts - t.groupby('psid').ts.transform('min')
    z['span'] = t.groupby('psid').ts.transform('max') - t.groupby('psid').ts.transform('min')
    for j in ['title', 'gist']:
        z[j + 'len'] = t[j].str.len()
    z['tag'] = pd.factorize(t.tag)[0]
    z['tagseen'] = t.groupby(['psid', 'tag']).cumcount()
    z['tagfreq'] = t.groupby(['psid', 'tag']).r.transform('size')
    z['vrank'] = t.groupby('psid').v.rank(ascending=False)
    for m in [0, 1, 2]:
        z[f'v{m}dist'] = (t.v - t.psid.map(t[t.r == m].set_index('psid').v)).abs()
    z2 = pd.DataFrame({'w_' + tm: t.text.str.contains(tm, regex=False) for tm in terms}, index=t.index)
    return t, pd.concat([z, z2], axis=1).astype(float).fillna(-1)


t, z = frame()
quality('integer selector, pred quota', predict(score, gp))
m = (t.fam != 'unique') & (t.r >= 3) & (t.goal >= 4)
pp = pd.Series(np.nan, index=t.index)
for f in range(5):
    tr = (t.fold != f) & m; te = (t.fold == f) & (t.r >= 3)
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=9, l2_regularization=2,
                                           random_state=1, early_stopping=False).fit(z[tr], t.key[tr])
    pp[te] = model.predict_proba(z[te])[:, 1]
k = m & pp.notna()
print('OOF AUC long-tail', round(roc_auc_score(t.key[k], pp[k]), 4), 'rows', int(k.sum()), flush=True)
for thr in [.3, .35, .4, .45, .5, .55]:
    keep = t[(t.r < np.minimum(t.goal, 3)) | ((t.goal < 4) & (t.r < t.goal)) | ((pp > thr) & (t.goal >= 4))]
    quality(f'thr {thr}', d.index.isin(keep.index))
pickle.dump((t, z, pp), open(OUT / 'res_pred.pkl', 'wb'))
