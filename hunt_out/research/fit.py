from explore import *
from scipy.special import expit
from collections import Counter
positive="summit fireworks sunset group pose band cake family toast first_dance together smile laughing smiling dancer rings stage view medal clapping selfie panorama ceremony portrait landscape bouquet friends candles crowd hug balloon guests".replace(" ","|").replace("_"," ")
negative="blurred tilted sign thumb menu hand_covers out_of_focus eyes_closed empty screen label bill ticket map entrance chair wall floor bottle table door queue receipt blurry grainy".replace(" ","|").replace("_"," ")

extras="blurry cheers kissing love gold huge photos photoshoot friends sunrise string clap exposure photo applause laughing kiss guest crowds couple portrait happy winner train ribbon overexposed blink competition claps hugging flowers holding people clap clap cheering laughing toast light birthday first_dance large confetti dancing landmark flash paper program overexposed trophy medals award winning celebration celebrat graduate award balcony solo focus stands goal heart packed".replace('_',' ').split()
terms=list(dict.fromkeys(positive.split('|')+negative.split('|')+extras))
def design(d,terms):
 txt=d.text.to_numpy()
 return sparse.csr_matrix(np.asarray([[t in s for t in terms] for s in txt],dtype=float))
def designfast(d,terms):
 path=OUT/'expl_features.pkl'
 if path.exists():
  cols,arr=pickle.load(open(path,'rb'))
  if terms==cols: return arr
 X=design(d,terms)
 pickle.dump((terms,X),open(path,'wb'))
 return X
A=designfast(d,terms)
def pairs(x,groups):
 ids=x.index.to_numpy()
 i,j=[],[]
 y=x.key.to_numpy()
 tt=x.title.to_numpy()
 for sid,h in x.groupby('sid').indices.items():
  pos=h[y[h]]; neg=h[~y[h]]
  for idx in pos:
   i.extend([ids[idx]]*len(neg));j.extend(ids[neg])
 i=np.asarray(i);j=np.asarray(j)
 taken=d.key.groupby(groups).transform('any').to_numpy()[j]
 same=groups.to_numpy()[i]==groups.to_numpy()[j]
 touched=d.poc.to_numpy()[j]
 return i,j,same,taken,touched
def fit(i,j,same,taken,touched,mask=None,robust=True,shrink=.3,X=A):
 keep=same|(~taken&~touched)
 if mask is not None:keep &=mask
 u,v=i[keep],j[keep]
 B=(X[u]-X[v]).tocsr();BT=B.T.tocsr()
 w0=np.where(same[keep],4.,1.)
 # margin of one point if tie breaks against the chosen frame
 margin=np.where((u<v)==same[keep],1.,0.)
 def fun(w,temp,cut,prior):
  m=margin-B@w
  r=np.logaddexp(0,m*temp)/temp
  f=expit(m*temp)
  if cut:
   g=1/(1+r*cut)
   r*=g;f*=g*g
  return w0@r+prior*(w@w), -BT@(w0*f)+2*prior*w
 w=np.zeros(B.shape[1])
 for s,cut,lam in ([(2,0,1),(3,.5,.2),(5,1,.1),(8,2,.05),(20,3,.01),(60,4,.005)] if robust else [(2,0,1)]):
  opt=minimize(fun,w,method='L-BFGS-B',jac=True,args=(s,cut,lam*shrink),options={'maxiter':350})
  w=opt.x
 return w
def pp(w,thr=.02):print({t:round(float(v),2) for t,v in sorted(zip(terms,w),key=lambda a:-a[1]) if abs(v)>thr})
def predict(scores,group=None,quota=None,truth=False,keys='title',reverse=False):
 story=d.true_story if truth else d.pred_story
 group=(d.g if truth else d.pg) if group is None else group
 if quota is None:quota=d.k if truth else d.pk
 t=d[['album','title','idx','nt','fam']].assign(S=story,G=group,Q=quota,P=scores)
 t=t[t.S!='Noise'].sort_values(['P','idx'],ascending=[False,reverse]).drop_duplicates('G')
 t=t.sort_values(['P','idx'],ascending=[False,True])
 fields=['album','S']
 if keys:t=t.drop_duplicates(fields+[keys])
 winners=t[t.groupby(fields).cumcount()<t.Q]
 return d.index.isin(winners.index)
def quality(name,flags):
 f=d.groupby('album').fam.first()
 y=dice(d,flags)
 print(name,round(y.mean(),3),y.groupby(f).mean().round(2).to_dict(),int(flags.sum()),int(d.key[flags].sum()))
def test(w,steps=[1,2,5,10,100],group=None):
 for v in steps:
  score=np.round((A@w)*v)
  for truth in [False,True]:
   quality(str(v)+'-'+str(truth),predict(score,truth=truth,group=group))
if __name__=='__main__':
 quality('base',d.old)
 for f in ['both','plain','template']:
  y=x if f=='both' else x[x.fam==f]
  params=pairs(y,d.g)
  w=fit(*params)
  np.save(OUT/('coef'+f+'.npy'),w)
  print(f);pp(w,.1)
  test(w,[1,5,100] if f=='both' else [1])

