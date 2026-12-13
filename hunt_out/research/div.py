from heur import *
from collections import defaultdict
def variants0(d):
 return ~d.temp & d.dt.le(46)
def groups(d,truth=True,r=46):
 S=d.true_story if truth else d.pred_story
 same=d['var'].where(d.temp,d.title.eq(d.title.shift())|(d.dt<r))
 return (~same|d.album.ne(d.album.shift())|S.ne(S.shift())).cumsum()
def inspectk(t,S,g):
 k=t.assign(sc=S,g=g)
 a=k[k.true_story!='Noise']
 z=a.sort_values(['sc','idx'],ascending=False).drop_duplicates('g').sort_values(['sid','sc','idx'],ascending=[True,False,True])
 z['chosen']=z.g.isin(a.g[a.key])
 z['rank']=z.groupby('sid').cumcount()
 z['miss']=z.chosen.groupby(z.sid).transform('min') # skip
 z['maxrank']=z['rank'].where(z.chosen).groupby(z.sid).transform('max')
 z['actual']=z['rank']<=z.maxrank
 z['short']=z.k<np.round(z.n/10).clip(1,15)
 z['skip']=z.actual&~z.chosen
 z['size']=z.g.map(a.groupby('g').size())
 return z
def simfeatures(z):
 vals=[]
 STOP=set('and in the of a with on from to is are an at for by it her his its as their or he she two near through stands camera behind other out'.split())
 for sid,f in z.groupby('sid'):
  prev=[]
  for r in f.itertuples():
   strings=[r.title.lower(),re.sub(r'</?\w+>',' ',r.gist.lower()),r.raw,re.sub(r'</?\w+>',' ',r.gist.lower()).rsplit(', ',1)[0],r.entity.lower()]
   tokens=[set(re.findall(r"[a-z0-9]+",v)) for v in strings]
   tokens+=[s-STOP for s in tokens]
   fts={'idx':r.idx,'num':len(prev)}
   for h,o in prev:
    for field in ['title','entity','nt','Labels','POI','tag']:
     if getattr(r,field)==getattr(h,field): fts[field+'0']=1
    for field,val in [('rows',abs(r.idx-h.idx)),('time',abs(r.ts-h.ts)),('gaps',abs(r.g-h.g))]:
     fts[field]=min(fts.get(field,100000),val)
    for i,(a,b) in enumerate(zip(tokens,o)):
     overlap=len(a&b)
     for lt,v in zip(['jac','min','ct','cos'],[overlap/max(1,len(a|b)),overlap/max(1,min(len(a),len(b))),overlap,overlap/max(1,len(a)*len(b))**.5]):
      name=lt+str(i);fts[name]=max(fts.get(name,0),v)
   vals.append(fts)
   if r.chosen:prev.append((r,tokens))
 return z.join(pd.DataFrame(vals).set_index('idx').fillna(0))
w=coefs(cs)
g=groups(d)
z=inspectk(d,A@w,g)
if __name__=='__main__':
 from sklearn.metrics import roc_auc_score
 z=simfeatures(z)
 z.to_pickle(OUT/'sim.pkl')
 for fam,h in z[z.fam!='unique'].groupby('fam'):
  print(fam,'skips',h.skip.sum(),'before any key',h[h.num==0].skip.sum(),'short',h[h.short].skip.sum())
  t=h[h.actual&(h.num>0)]
  scores={}
  for c in t.columns[t.columns.get_loc('num'):]:
   s=t[c].fillna(1000000);roc=roc_auc_score(t.skip,s)
   scores[c]=round(roc,3)
  print(sorted(scores.items(),key=lambda a:-abs(a[1]-.5))[:11])
  print(t.groupby('skip')[['gaps','rows','time','nt0','title0','Labels0','entity0','jac0','jac2','jac6','jac5','tag0']].mean().round(3).T)
  for c in ['jac0','jac2','jac7','jac6']:
   print(c,t[~t.skip][c].max(),pd.crosstab(np.floor(t[c]*10),t.skip).T.to_dict('list'))


