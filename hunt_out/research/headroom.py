"""Where is the remaining highlight error? Oracle quota, oracle stories, oracle scene choice."""
from div import *
w=np.round(np.load(OUT/'coefboth.npy')/1.07)
gp=groups(d,False); later=d.groupby(gp).cumcount().to_numpy()>0; s=A@w+.5*later
quality('integer, pred quota',predict(s,gp))
kq=d.groupby(['album','pred_story']).key.transform('sum').clip(lower=1)
quality('oracle quota (true keys in pred story)',predict(s,gp,quota=kq))
gt=groups(d,True); lt=d.groupby(gt).cumcount().to_numpy()>0
quality('true stories+true k',predict(A@w+.5*lt,gt,truth=True))
quality('oracle key score, pred quota',predict(d.key.astype(float)*10+s*0,gp))
