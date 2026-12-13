from div import *
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import roc_auc_score
def data0(d,g,s):
 non=d.true_story!='Noise'
 u=d[non].copy()
 u['grp']=g[non];u['v']=s[non]; e=u.groupby('grp')
 u['idx0']=e.cumcount();u['j0']=e.cumcount(ascending=False);u['len0']=u.idx0+u.j0+1
 u['cnt']=u.groupby('sid').grp.transform('nunique')
 u['rk0']=u.groupby('sid').grp.rank(method='dense')-1
 t=u.sort_values(['v','idx'],ascending=False).drop_duplicates('grp').sort_values(['sid','v','idx'],ascending=[True,False,True])
 t=t.drop_duplicates(['sid','title']).copy()
 t['goal']=np.round(t.n/10).clip(1,15)
 t['r']=t.groupby('sid').cumcount()
 t['avail']=t.groupby('sid').r.transform('size')
 z=t[['len0','n','r','goal','avail','cnt','rk0','idx0','j0','v','seq','dt','ndt','temp']].copy()
 z['diff']=t.r-t.goal;z['pos']=t.seq/t.n;z['frac']=t.r/t.avail;z['reduc']=t.avail-t.goal;z['pos2']=t.rk0/t.cnt
 z['before']=t.seq-t.idx0;z['after']=t.n-t.seq-t.j0-1
 z['start']=t.idx0==0;z['end']=t.j0==0
 for j in ['title','gist','text','entity','suffix']:
  z[j+'len']=t[j].str.len()
 z['entcount']=t.text.str.count('</')
 z['nwords']=t.text.str.split().str.len()
 z['daytime']=t.timestamp.str[11:13].astype(int)
 z['span']=t.ts.groupby(t.sid).transform('max')-t.ts.groupby(t.sid).transform('min')
 for col in ['v','dt','ndt','ts']:
  for m in ['first','last','min','max','std','mean']:
   z[col+'_'+m]=t.grp.map(e[col].agg(m))
 z['begin']=t.ts-z.ts_first;z['finish']=z.ts_last-t.ts
 z['elapsed']=t.ts-t.ts.groupby(t.sid).transform('min')
 for col in ['tag','Labels','nt','entity','POI','POI_cat','v','idx0','len0']:
  z[col+'freq']=t.groupby(['sid',col]).r.transform('size')
  z[col+'seen']=t.groupby(['sid',col]).cumcount()
  z[col+'types']=t.groupby('sid')[col].transform('nunique')
  z[col+'count']=t[col].map(t[col].value_counts())
 for col in ['v','seq','rk0','ts','len0','idx0']:
  for m in [0,1,2]:
   delta=t[col]-t.sid.map(t[t.r==m].set_index('sid')[col])
   z[col+str(m)+'dist']=delta.abs()
 for col in ['v','idx0','len0']:
  z[col+'rank']=t.groupby('sid')[col].rank(ascending=False)
 z2=pd.DataFrame({w:t.text.str.contains(w,regex=False) for w in terms if w in sum(cs.values(),[])})
 z=pd.concat([z,z2],axis=1)
 return t,z.astype(float).fillna(-1)
def go(t,z):
 m=(t.fam!='unique') & (t.r>=3)&(t.goal>=4)
 for mask in [m,m&t.temp,m&~t.temp,m&(t.k<t.goal)]:
  w=z[mask];y=t.key[mask]
  dt=DecisionTreeClassifier(max_depth=3,min_samples_leaf=20).fit(w,y)
  print(len(w),export_text(dt,feature_names=list(w),show_weights=True),flush=True)
  met=ExtraTreesClassifier(n_estimators=80,min_samples_leaf=5,random_state=0).fit(w,y)
  print(pd.Series(met.feature_importances_,index=w.columns).nlargest(14).round(3).to_dict(),flush=True)
 flags=[]
 for f in range(5):
  tr=(t.fold!=f)&m;te=t.fold==f
  model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=9,l2_regularization=2,random_state=1,early_stopping=False)
  model.fit(z[tr],t.key[tr])
  flags.append(pd.Series(model.predict_proba(z[te])[:,1],index=t[te].index))
 pp=pd.concat(flags).loc[t.index]
 for fam in ['template','plain']:
  k=(t.fam==fam)&m
  print(fam,roc_auc_score(t.key[k],pp[k]))
 for thr in [.3,.4,.45,.5,.55,.6,.65]:
  test=t[(t.r<np.minimum(t.goal,3))|((pp>thr)&(t.goal>=4))]
  quality(str(thr),d.index.isin(test.index))
if __name__=='__main__':
 g=groups(d);s=A@w+.5*(d.groupby(g).cumcount().to_numpy()>0)
 t,z=data0(d,g,s);pickle.dump((t,z),open(OUT/'res.pkl','wb'))
 go(t,z)

