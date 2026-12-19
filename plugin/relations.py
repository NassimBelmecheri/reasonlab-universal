"""Fit a small decision tree from pixel and object relations, with copy as a class."""
from functools import lru_cache
import numpy as np
from .programs import FEATURES,objects

@lru_cache(maxsize=128)
def planes(shape,raw):
    g=np.frombuffer(raw,dtype=np.uint8).reshape(shape)
    result={'self':g}
    p=np.pad(g,1,constant_values=10)
    adjacent=[]
    for y,x in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(1,1),(1,-1),(-1,1)):
        z=p[1+y:1+y+shape[0],1+x:1+x+shape[1]]
        result[f'offset_{y}_{x}']=z
        adjacent.append((z>0)&(z<10))
    result['neighbors4']=np.sum(adjacent[:4],axis=0)
    result['neighbors8']=np.sum(adjacent,axis=0)
    for axis,name in [(0,'column'),(1,'row')]:
        result[name+'_count']=np.broadcast_to((g!=0).sum(axis=axis,keepdims=True),shape)
        result[name+'_max']=np.broadcast_to(g.max(axis=axis,keepdims=True),shape)
    for name in FEATURES+['area','width','height']:
        result[name]=np.zeros(shape,dtype=int)
    for o,flags in objects(g):
        idx=tuple(zip(*o))
        for name in flags:result[name][idx]=1
        result['area'][idx]=len(o)
        result['width'][idx]=int(np.ptp(idx[1]))+1
        result['height'][idx]=int(np.ptp(idx[0]))+1
    return result

def features(g):
    return planes(g.shape,g.tobytes())

def fit(xs,ys):
    if any(g.shape!=y.shape for g,y in zip(xs,ys)):return
    fs=list(map(features,xs))
    labels=np.concatenate([np.where(g==y,10,y).ravel() for g,y in zip(xs,ys)])
    if len(set(labels))<=1:return
    data={name:np.concatenate([f[name].ravel() for f in fs]) for name in fs[0]}
    def impurity(hist):
        return hist.sum()-(hist@hist)/max(hist.sum(),1)
    def grow(idx,depth):
        y=labels[idx]
        hist=np.bincount(y,minlength=11)
        if hist.max()==len(idx):return 'X' if y[0]==10 else int(y[0])
        if depth==0:raise ValueError()
        best=None
        for name,all_values in data.items():
            vals=all_values[idx]
            if vals.min()==vals.max():continue
            for v in np.unique(vals)[:15]:
                mask=vals==v
                if min(mask.sum(),len(idx)-mask.sum())<2:continue
                h=np.bincount(y[mask],minlength=11)
                score=impurity(h)+impurity(hist-h)
                if best is None or score<best[0]:best=score,name,int(v),mask
        if best is None:raise ValueError()
        _,name,v,mask=best
        return ['where',['feature_is',name,v],grow(idx[mask],depth-1),grow(idx[~mask],depth-1)]
    try:return grow(np.arange(len(labels)),4)
    except ValueError:return
