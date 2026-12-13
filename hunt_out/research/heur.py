from fit import *
cs={4:"summit sunset fireworks".split(),
3:"pose family toast dancer band group laughing stage cake together smiling medal kiss cheers".split()+['first dance'],
2:"smile friends landscape portrait rings candles view selfie panorama crowd bouquet clapping hug".split(),
1:"guests balloon".split(),
-1:"queue bottle ticket table floor door map chair wall entrance".split(),
-2:"grainy label empty".split(),
-3:"screen bill".split()+["eyes closed"],
-4:"menu tilted blurry blurred sign thumb".split()+["out of focus","hand covers"]}
def coefs(cs):return np.array([next((q for q,l in cs.items() if t in l),0) for t in terms])
def check(score,groups=d.g,verb=True):
 win=d.assign(S=score).sort_values(['S','idx'],ascending=False).drop_duplicates(groups.name if groups.name in d else 'g')
 a=d[d.key].copy();a['s']=score[a.index]
 a['right']=a.index.isin(win.index)
 f=win.copy();f['q']=f.groupby('sid').S.transform('size')
 f['distinct']=f.groupby('sid').title.transform('nunique')
 f['k0']=np.minimum(f.distinct,np.clip(np.round(f.n/10),1,15))
 f=f[f.true_story!='Noise']
 print('within',a.groupby('fam').right.agg(['size','sum','mean']).round(3).to_dict())
 print('quota',f.groupby('sid').first().groupby('fam').apply(lambda v:(v.k-v.k0).value_counts()).to_dict())
 if verb:
  quality('pred',predict(score))
  quality('true',predict(score,truth=True))
 return a,f
if __name__=='__main__':
 for w in [coefs(cs),np.round(np.load(OUT/'coefboth.npy')/1.07)]:
  score=A@w
  a,f=check(score)
  z=f[~f.selected&~f.poc].merge(a[['sid','s','idx']],on='sid',suffixes=('','_pos'))
  for fam,v in z[z.fam!='unique'].groupby('fam'):
   bad=v[(v.S>v.s)|((v.S==v.s)&(v.idx<v.idx_pos))];print(fam,len(bad),bad.sid.nunique())
   print(bad.title.value_counts().head(7).to_dict(),bad.story_type.value_counts().head(6).to_dict())

