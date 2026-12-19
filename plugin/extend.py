"""Induce local rewrite rules and search for repeated panels."""
import numpy as np

def induce(xs,ys):
    if any(x.shape!=y.shape for x,y in zip(xs,ys)):return {}
    # Intersect local changes around training anchors. Require repeated evidence.
    patterns={}
    counts={}
    for x,y in zip(xs,ys):
        for i,j in zip(*np.where(x!=0)):
            color=int(x[i,j])
            if np.count_nonzero(x==color)>12:continue
            local=set()
            for a in range(max(0,i-3),min(len(x),i+4)):
                for b in range(max(0,j-3),min(x.shape[1],j+4)):
                    if x[a,b]!=y[a,b]:
                        local.add((int(a-i),int(b-j),int(x[a,b]),int(y[a,b])))
            patterns.setdefault(color,local.copy()).intersection_update(local)
            counts[color]=counts.get(color,0)+1
    return {c:sorted(p) for c,p in patterns.items() if p and counts[c]>1}

def stamp(g,rules):
    h=g.copy()
    for c,pattern in rules.items():
        for i,j in zip(*np.where(g==c)):
            for dy,dx,old,new in pattern:
                a,b=i+dy,j+dx
                if 0<=a<len(g) and 0<=b<g.shape[1] and g[a,b]==old:
                    h[a,b]=new
    return h

def panels(g,n,mode):
    if any(i%n for i in g.shape):raise ValueError()
    v=[part for row in np.split(g,n) for part in np.split(row,n,axis=1)]
    key=lambda x:len(np.unique(x)) if mode=='diverse' else np.count_nonzero(x)
    return max(v,key=key) if mode!='sparse' else min(v,key=key)

def extras(xs,ys):
    rules=induce(xs,ys)
    ops={'reflect_left':lambda g:np.hstack([np.fliplr(g),g]),
         'reflect_up':lambda g:np.vstack([np.flipud(g),g]),
         'repeat_rows':lambda g:np.vstack([g,g]),'repeat_columns':lambda g:np.hstack([g,g])}
    if rules:ops['learn_local']=lambda g:stamp(g,rules)
    for n in (2,3):
        for m in ['diverse','sparse','dense']:
            ops[f'panel_{n}_{m}']=lambda g,n=n,m=m:panels(g,n,m)
    return ops,rules
