import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
from build2 import research_model
from serving2 import scene_keys_int
from div import groups
import numpy as np
fit, w, model = research_model()
d = fit.d
gp = groups(d, False)
later = d.groupby(gp).cumcount().to_numpy() > 0
S = fit.A @ w
x = d[d.album == d.album.iloc[0]]
counts = x.groupby("pred_story").pred_key.sum().to_dict()
f, s = scene_keys_int(x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(), x.pred_story.to_numpy(), counts, model)
ref = (S + .5 * later)[x.index]
diff = np.flatnonzero(np.abs(s - ref) > 1e-9)
print('score diffs', len(diff), 'of', len(x))
for i in diff[:5]:
    r = x.iloc[i]
    print(s[i], ref[i], later[x.index[i]], repr(r.text[:150]))
    print([t for t, v in model['weights'] if t in r.text], [t for t, v in zip(fit.terms, w) if v and t in r.text])
