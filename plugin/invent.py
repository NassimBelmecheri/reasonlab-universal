"""Induce new expression trees from demonstrations, without test inputs."""
from itertools import combinations
import numpy as np
from .programs import FEATURES,objects,evaluate,encode,size
from .arc import box

def selectors(xs,ys):
    positives=[]
    negatives=[]
    crop_labels=[]
    for g,y in zip(xs,ys):
        regions=[]
        for o,flags in objects(g):
            a,b,c,d=box(o)
            if np.array_equal(g[a:c,b:d],y):regions.append(flags)
            if g.shape==y.shape:
                pts=tuple(zip(*o))
                (positives if (g[pts]!=y[pts]).any() else negatives).append(flags)
        crop_labels.append(regions)
    for k in (1,2):
        for terms in combinations(FEATURES,k):
            predicate=set(terms)
            selected=['select',*terms]
            if all(any(predicate<=f for f in group) for group in crop_labels):
                yield ['crop',selected]
            if positives and all(predicate<=f for f in positives) and not any(predicate<=f for f in negatives):
                colors=set.intersection(*(set(map(int,y.flat)) for y in ys))
                for c in sorted(colors|{0}):yield ['where',selected,c,'X']
    # Unsupervised candidates for changed output size and shape.
    for feature in FEATURES:
        yield ['select',feature]
        yield ['crop',['select',feature]]

def mosaic(xs,ys):
    ratios=set()
    for x,y in zip(xs,ys):
        if any(a%b for a,b in zip(y.shape,x.shape)):return
        ratios.add(tuple(a//b for a,b in zip(y.shape,x.shape)))
    if len(ratios)!=1:return
    h,w=ratios.pop()
    if not 2<=h*w<=12 or max(h,w)>5:return
    atoms=['X',['lr','X'],['ud','X'],['lr',['ud','X']],['transpose','X'],['not','X'],['mask','X']]
    rows=[]
    for i in range(h):
        row=[]
        for j in range(w):
            for expr in atoms:
                if all(np.array_equal(evaluate(expr,x),y[i*len(x):(i+1)*len(x),j*x.shape[1]:(j+1)*x.shape[1]]) for x,y in zip(xs,ys)):
                    row.append(expr)
                    break
            else:return
        rows.append(row[0] if w==1 else ['hcat',*row])
    yield rows[0] if h==1 else ['vcat',*rows]

def spatial(xs,ys):
    if not all(g.shape==y.shape for g,y in zip(xs,ys)):return
    common=set.intersection(*(set(map(int,y.flat)) for y in ys))
    # Infer a shared translation from foreground boxes.
    if all(g.any() and y.any() for g,y in zip(xs,ys)):
        shifts={tuple(map(int,np.argwhere(y).min(0)-np.argwhere(g).min(0))) for g,y in zip(xs,ys)}
        if len(shifts)==1:yield ['shift',*shifts.pop(),'X']
    for n in (1,2,3):
        spread=['repeat',n,'dilate','X']
        yield spread
        for c in sorted(common):
            yield ['overlay','X',['where',spread,c,0]]
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        shifted=['shift',dy,dx,'X']
        yield shifted
        yield ['overlay','X',shifted]
    for c in sorted(common):
        yield ['where',['and',['rows','X'],['cols','X']],c,'X']

def invent(xs,ys):
    unique={}
    from .relations import fit
    tree=fit(xs,ys)
    if tree:unique[encode(tree)]=("induced_tree",size(tree))
    for source,gen in [('mosaic',mosaic),('relations',selectors),('spatial',spatial)]:
        for expr in gen(xs,ys):
            unique.setdefault(encode(expr),(source,size(expr)))
    return unique
