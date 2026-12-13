import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_layer as tl
c = tl.collect(); nonu = (~c.unique).to_numpy().astype(bool)
c['sid'] = c.idx.map(lambda i: tl.d.album[i] + '|' + str(tl.d.pred_story[i]))
p = np.load(tl.OUT / 'rerank_p_d.npy')
t = c.assign(p=np.where(nonu, p, -c.r.to_numpy())).sort_values(['sid', 'p'], ascending=[True, False])
t['q'] = t.groupby('sid').cumcount()
for top in [2, 3, 4]:
    for thr in [.35, .4, .45, .5]:
        big = (t.goal >= 4) & nonu[t.index]
        keep = np.where(big, (t.q < top) | (t.p > thr), t.q < t.goal)
        tl.fit.quality(f'rerank+thr top{top} thr{thr}', tl.d.index.isin(t.idx[keep]))
