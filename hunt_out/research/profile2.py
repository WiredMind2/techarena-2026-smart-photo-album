import sys, pickle, re, json, time
from pathlib import Path
import numpy as np, pandas as pd
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'hunt_out'))
from train_choice import *
from check_choice import reference, read_model
from serving import scene_keys
from review import dice

def prepare():
 d=data()
 ref=reference(d)
 data0=pd.concat([pd.read_csv(p,sep='\t') for p in sorted((ROOT/'train').glob('*.txt'))],ignore_index=True)
 for col in ['Caption','Labels','POI','POI_cat','Gap_from_prev','timestamp','story_type']:
  d[col]=data0[col]
 d['pred_story']=ref.story_id
 d['pred_type']=ref.story_type
 d['pred_key']=ref.key_photo.eq("Y")
 d['idx']=d.index
 prior=read_model('all',d.iloc[:,:7])
 preds=[]; scores=[]; ins=[]; grps=[]
 for a,x in d.groupby('album',sort=False):
  f=x.fold.iloc[0];model=read_model(f,d.loc[d.fold!=f].iloc[:,:7])
  counts=x.groupby('pred_story').pred_key.sum().to_dict()
  flags,s=scene_keys(x.title.tolist(),x.gist.tolist(),x.pred_story.to_numpy(),counts,model)
  preds.extend(flags=='Y'); scores.extend(s)
  g=runs(x,x.pred_story,model[4])
  grps.extend(g+int(x.index.min()))
  cc=x.groupby('true_story').key.sum().to_dict()
  flags,s=scene_keys(x.title.tolist(),x.gist.tolist(),x.true_story.to_numpy(),cc,prior);ins.extend(s)
 d['old']=preds;d['score']=scores;d['sc']=ins;d['pg']=grps
 d['seq']=d.groupby(['album','true_story']).cumcount()
 d['sid']=d.groupby(['album','true_story']).ngroup()
 d['n']=d.groupby('sid').key.transform('size')
 d['k']=d.groupby('sid').key.transform('sum')
 d['pk']=d.groupby(['album','pred_story']).pred_key.transform('sum')
 d['suffix']=d.gist.str.rsplit(', ',n=1).str[-1]
 d['var']=d.suffix.isin(prior[4])
 d['temp']=d.groupby('album')['var'].transform('mean')>.1
 d['fam']=np.where(d.temp,"template",np.where(d.groupby('album').title.transform('nunique')/d.groupby('album').title.transform('size')>.6,"unique","plain"))
 d['text']=(d.title+" "+d.gist).str.lower()
 d['g']=runs(d,d.true_story,prior[4])
 d['i']=d.groupby('g').cumcount()
 d['j']=d.groupby('g').cumcount(ascending=False)
 d['m']=d.i+d.j+1
 d['selected']=d.groupby('g').key.transform('any')
 d['chosen']=d.groupby('g').old.transform('any')
 d['poc']=d.groupby(['album','true_story','title']).key.transform('any')
 d['smax']=d.groupby('g').sc.transform('max')
 d['gap']=d.Gap_from_prev.str.extract('([0-9]+)',expand=False).fillna(0).astype(float)*d.Gap_from_prev.str[-1].map({'h':3600,'s':1,'m':60,'d':86400}).fillna(0)
 print('old',dice(d,d.old).mean(),d.shape)
 print(d.columns)
 d.to_pickle(OUT/'profile2.pkl')

if __name__=="__main__": prepare()
