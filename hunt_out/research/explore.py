import sys,re,os,pickle
from pathlib import Path
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'hunt_out'))
from train_choice import *
from review import dice
d=pd.read_pickle(OUT/'profile2.pkl')
p=pickle.load(open(OUT/'model_all.pkl','rb'))['model']
d['ts']=sp._parse_timestamps(d.timestamp)[0]*1e-9
d['dt']=d.groupby('album').ts.diff().fillna(9999)
d['ndt']=-d.groupby('album').ts.diff(-1).fillna(-9999)
d['tag']=d.gist.str.extract(r'<(\w+?)\d+>',expand=False).fillna('-')
d['raw']=d.text.str.replace(r"</?\w+>", " ",regex=True)
d['entity']=d.gist.str.extract(r'<\w+?\d+>([^<>]+)</',expand=False).fillna('-').str.lower()
d['nt']=d.title.str.replace(r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of ","",regex=True).str.split().str[:4].str.join(" ")
x=d[(d.true_story!='Noise')&(d.fam!='unique')].copy()

def inputs(x, allfeatures=True):
 words=[t for t,c in p[0].items() if abs(c)>.8]+['landscape','portrait','hug','grainy','blur','blinks','laugh','closed','covers','screenshot','sunrise','solo','clap','clapping','balloons','friends','wedding','lights','drinks','food','portrait','selfie','staff','receipts','obscured','sun','crowded','passer','celebration','landmark','smiles','shot','dance','holding','hands','running','finish','zoom','celebrate','couple','cheering','winner','certificate','sunrise','dancing','laughter','blurry','out of frame','out of focus','hand covers','finger','hand','blink','cropped','off-centre','dishes','candle','paper','program','info','program','soft focus','frame','document','price','logo','clock','payment','printed','room','cheers','people','ceremony','surprise','alone','tears','exposed']
 terms=list(dict.fromkeys(words+[t for t,c in p[2].items() if abs(c)>=2]))
 lex={t:x.raw.str.contains(t,regex=False) for t in terms}
 if not allfeatures: return lex
 f={}
 for t,feat in [('tag',x.tag),('label',x.Labels)]:
  for w in feat.value_counts().loc[lambda a:a>=200].index:
   f[t+'_'+w]=feat==w
 for t,feat in [('dt',x.dt),('ndt',x.ndt)]:
  for a in [5,10,45,60,120,180,240,300,450]:
   f[t+str(a)]=feat.gt(a)
 for t in ['title','nt','entity','tag','Labels','POI']:
  a=x.groupby(['sid',t]).key.transform('size')
  f[t+'-common']=np.log(a)
  f[t+'-prev']=x[t]==x[t].shift(1)
  f[t+'-next']=x[t]==x[t].shift(-1)
  f[t+'-first']=~x.duplicated(['sid',t])
  f[t+'-last']=~x.duplicated(['sid',t],keep='last')
 for t in ['title','gist','entity']:
  f['len'+t]=np.log(1+x[t].str.len())
 f['n_ent']=x.gist.str.count('</')
 f['last']=x.j==0;f['first']=x.i==0
 f['a']=x.i/5;f['b']=x.i/x.m;f['c']=np.log1p(x.j)
 f['e']=np.log1p(x.m);f['m']=x.m/5
 f['pos']=x.seq/x.n;f['rev']=x.seq/20
 f['logpos']=np.log1p(x.seq);f['left']=np.log(x.n-x.seq)
 f['open']=x.seq==0;f['end']=x.seq==x.n-1
 f['gf']=(x.seq-x.i)==0
 f['gs']=(x.seq-x.i)/x.n
 f['ge']=(x.seq+x.j)/x.n
 f['temp']=x.temp
 f['firstgap']=np.log(x.dt.clip(1,600)).groupby(x.g).transform('first')
 f['lastgap']=np.log(x.ndt.clip(1,600)).groupby(x.g).transform('last')
 f['duration']=np.log(1+x.ts.groupby(x.g).transform('last')-x.ts.groupby(x.g).transform('first'))
 f['gap']=np.log(x.dt.clip(1,600));f['ngap']=np.log(x.ndt.clip(1,600))
 return lex|f
def learn_ex(x):
 F=inputs(x);mat=sparse.csr_matrix(pd.DataFrame(F).to_numpy(float))
 for fam in ['plain','template']:
  for mode in ['both','within','between']:
   mask=x.fam.eq(fam).to_numpy()
   X=mat[mask];t=x[mask].reset_index(drop=True)
   pool,start=make_pool(t,t.g)
   origin=np.repeat(pool[start],np.diff(np.r_[start,len(pool)]))
   same=t.g.values[origin]==t.g.values[pool]
   if mode!='both':
    pool=pool[(same if mode=='within' else ~same)|(pool==origin)]
    start=np.flatnonzero(t.key.values[pool])
   scale=np.full(len(F),2.)
   weights=learn(X,pool,start,scale,scale=.05)
   z=pd.Series(weights,index=list(F)).sort_values(ascending=False)
   print(fam,mode, {k:round(v,2) for k,v in z.items() if abs(v)>.49},flush=True)
if __name__=='__main__':learn_ex(x)

