"""ARC capability search. No execution of generated source."""
from collections import Counter
from functools import lru_cache
import numpy as np
import json

def grid(x):
    g=np.asarray(x)
    if g.ndim!=2 or not (1<=min(g.shape)<=max(g.shape)<=30) or g.dtype.kind not in 'iub' or g.min()<0 or g.max()>9:
        raise ValueError('grid outside ARC bounds')
    return g.astype(np.uint8,copy=False)

def bg(g):
    return int(np.bincount(g.ravel()).argmax())

def components(g,back,diag=False,mono=True):
    unseen=set(zip(*np.where(g!=back)))
    out=[]
    while unseen:
        a,b=min(unseen)
        unseen.remove((a,b))
        pts=[(a,b)]
        for y,x in pts:
            for dy,dx in ((1,0),(-1,0),(0,1),(0,-1))+(((1,1),(1,-1),(-1,1),(-1,-1)) if diag else ()):
                p=(y+dy,x+dx)
                if p in unseen and (not mono or g[p]==g[a,b]):
                    pts.append(p)
                    unseen.remove(p)
        out.append(pts)
    return sorted(out,key=len,reverse=True)

def box(pts):
    y,x=zip(*pts)
    return tuple(map(int,(min(y),min(x),max(y)+1,max(x)+1)))

def describe(g):
    b=bg(g)
    objs=components(g,b)
    boxes=[box(o) for o in objs[:6]]
    rows=[i for i,v in enumerate(g) if len(set(v))==1]
    cols=[i for i,v in enumerate(g.T) if len(set(v))==1]
    holes=[p for p in components((g==b).astype(int),0) if all(0<y<len(g)-1 and 0<x<g.shape[1]-1 for y,x in p)]
    return dict(shape=g.shape,colors=dict(Counter(map(int,g.flat))),background_guess=b,
        objects4=len(objs),objects8=len(components(g,b,True)),boxes=boxes,
        bbox_offsets=[[j,i,c-a,d-z] for i,(a,z,_,_) in enumerate(boxes) for j,(c,d,_,_) in enumerate(boxes[:i])],
        holes=len(holes),uniform_lines=[rows,cols],
        symmetry=[name for name,h in [('left-right',g[:,::-1]),('up-down',g[::-1]),('transpose',g.T)] if np.array_equal(g,h)])

def constraints(xs,ys):
    rules=[]
    for name,f in [('same',lambda h,w:(h,w)),('transpose',lambda h,w:(w,h)),
                   ('self_product',lambda h,w:(h*h,w*w))]+[(f'scale{n}',lambda h,w,n=n:(n*h,n*w)) for n in range(2,6)]:
        if all(f(*x.shape)==y.shape for x,y in zip(xs,ys)):rules.append(name)
    return dict(shape_rules=rules,colors_preserved=all(set(x.flat)==set(y.flat) for x,y in zip(xs,ys)),
        pairs=[dict(source=describe(x),target=describe(y),changed=int((x!=y).sum()) if x.shape==y.shape else None,
                    introduced=sorted(map(int,set(y.flat)-set(x.flat)))) for x,y in zip(xs,ys)])

def select(g,mode,b,diag=False):
    if mode=='crop': pts=list(zip(*np.where(g!=b)))
    else:
        objects=components(g,b,diag,False)
        if not objects: raise ValueError()
        pts=objects[0 if mode=='largest' else -1]
    if not pts:raise ValueError()
    a,c,d,e=box(pts)
    return g[a:d,c:e]

def fill(g,color):
    h=g.copy()
    for pts in components((g==0).astype(int),0):
        if all(0<i<len(g)-1 and 0<j<g.shape[1]-1 for i,j in pts):
            h[tuple(zip(*pts))]=color
    return h

def gravity(g):
    h=np.zeros_like(g)
    for i,c in enumerate(g.T):
        vals=c[c!=0]
        if len(vals):h[-len(vals):,i]=vals
    return h

def operations(ys):
    ops={'flip_lr':np.fliplr,'flip_ud':np.flipud,'transpose':lambda g:g.T,
         'rotate90':np.rot90,'rotate180':lambda g:np.rot90(g,2),'rotate270':lambda g:np.rot90(g,3),
         'gravity_down':gravity,'mirror_right':lambda g:np.hstack([g,np.fliplr(g)]),
         'mirror_down':lambda g:np.vstack([g,np.flipud(g)]),
         'self_mask':lambda g:np.kron(g!=0,g),'negative_mask':lambda g:np.kron(g==0,g),
         'compress':lambda g:g[np.r_[True,np.any(g[1:]!=g[:-1],axis=1)]][:,np.r_[True,np.any(g[:,1:]!=g[:,:-1],axis=0)]]}
    for mode in ('crop','largest','smallest'):
        for base in ('zero','mode'):
            ops[mode+'_'+base]=lambda g,m=mode,b=base:select(g,m,0 if b=='zero' else bg(g))
    for n in range(2,6):
        ops[f'scale{n}']=lambda g,n=n:g.repeat(n,0).repeat(n,1)
        ops[f'tile{n}']=lambda g,n=n:np.tile(g,(n,n))
    for c in sorted(set.intersection(*(set(map(int,y.flat)) for y in ys))-{0}):
        ops[f'fill_holes_{c}']=lambda g,c=c:fill(g,c)
    return ops

def fit_map(gs,ys):
    lut={}
    for g,y in zip(gs,ys):
        if g.shape!=y.shape:return
        for a,b in zip(g.flat,y.flat):
            if lut.setdefault(int(a),int(b))!=b:return
    return {k:v for k,v in lut.items() if k!=v}

def error(g,y):
    if g.shape!=y.shape:return 1+sum(abs(a-b) for a,b in zip(g.shape,y.shape))/60
    return float((g!=y).mean())

def discrepancy(gs,ys):
    out=[]
    for i,(g,y) in enumerate(zip(gs,ys)):
        if np.array_equal(g,y):continue
        row=dict(pair=i,got=g.shape,want=y.shape)
        if g.shape==y.shape:
            p=np.argwhere(g!=y)
            row.update(errors=len(p),region=box(p),examples=[[int(a),int(b),int(g[a,b]),int(y[a,b])] for a,b in p[:5]])
        out.append(row)
    return out

class Search:
    def __init__(self,width=10,depth=3,limit=800,memory=None,model=None,enhanced=True):
        self.enhanced=enhanced
        self.width,self.depth,self.limit=width,depth,limit
        self.memory=memory if memory is not None else {}
        self.model=model

    def solve(self,train,tests):
        xs=[grid(e['input']) for e in train]
        ys=[grid(e['output']) for e in train]
        test=[grid(x) for x in tests]
        if not xs or not test:raise ValueError('empty task')
        ops=operations(ys)
        from .extend import extras
        more,rules=extras(xs,ys)
        ops.update(more)
        facts=constraints(xs,ys)
        from .programs import describe_objects,compile_expr,size,encode
        from .invent import invent
        costs={}
        invented={}
        if self.enhanced:
            facts['objects']=[describe_objects(g) for g in xs]
        def register(name):
            if type(name)==str and name.startswith('@') and self.enhanced:
                try:
                    ops[name]=compile_expr(name)
                    costs[name]=size(json.loads(name[1:]))
                except (ValueError,TypeError,RecursionError):return False
            return True
        names=sorted(ops)
        log=[]; valid=[]; seen=set(); frontier=[((),xs)]
        attempted=0
        def apply(gs,p):
            for name in p:
                gs=[grid(ops[name](g)) for g in gs]
            return gs
        def consider(p,source,base=None):
            nonlocal attempted
            attempted+=1
            if len(p)>6 or any(type(n)!=str for n in p):return
            if not all(register(n) and n in ops for n in p):return
            try:gs=apply(xs,p) if base is None else apply(base,p[-1:])
            except (ValueError,TypeError,IndexError,RecursionError):return
            loss=sum(map(error,gs,ys))/len(xs)
            lut=fit_map(gs,ys)
            row=dict(program=p,source=source,loss=loss)
            log.append(row)
            if lut is not None:
                table=np.array([lut.get(i,i) for i in range(10)],dtype=np.uint8)
                if all(np.array_equal(table[g],y) for g,y in zip(gs,ys)):
                    row.update(exact=True,mapping=lut,complexity=sum(costs.get(n,2) for n in p)+len(lut)*3+(sum(map(len,rules.values())) if "learn_local" in p else 0))
                    valid.append(row)
            if self.enhanced and source not in ('identity','local'):return
            signature=tuple((g.shape,g.tobytes()) for g in gs)
            if signature in seen:return
            seen.add(signature)
            return loss,p,gs
        consider((),'identity')
        for s in sorted(self.memory,key=lambda s:-self.memory[s])[:12]:
            if attempted>=self.limit:break
            consider(tuple(json.loads(s)),'memory')
        names=sorted(names,key=lambda n:(n not in facts['shape_rules'] and not(n=='self_mask' and 'self_product' in facts['shape_rules']),n))
        if self.enhanced and self.depth and attempted<self.limit:
            invented=invent(xs,ys)
            for name,(origin,weight) in invented.items():
                if attempted>=self.limit:break
                consider((name,),origin)
        for level in range(self.depth):
            nxt=[]
            for p,base in frontier:
                for n in names:
                    if attempted>=self.limit:break
                    entry=consider(p+(n,),'local',base)
                    if entry:nxt.append(entry)
            frontier=[(p,gs) for _,p,gs in sorted(nxt,key=lambda z:z[:2])[:self.width]]
            if not frontier or attempted>=self.limit or any(r['complexity']<=2*(level+1) for r in valid):break
        calls=[]
        if self.model and not valid:
            for turn in range(2):
                best=min(log,key=lambda z:z['loss'])
                feedback=discrepancy(apply(xs,best['program']),ys)
                packet=dict(train=train,features=facts,allowed=names,closest=best['program'],mismatch=feedback,
                            avoid=[z['program'] for z in log if z['source']=='model'])
                try:proposals,usage=self.model(packet,turn)
                except Exception as exc:
                    calls.append(dict(error=type(exc).__name__));break
                calls.append(dict(usage=usage,programs=proposals,feedback=feedback))
                for p in proposals[:12]:
                    if self.enhanced and isinstance(p,dict) and 'expr' in p:
                        p=[encode(p['expr'])]
                    if isinstance(p,list):consider(tuple(p),'model')
                if valid:break
        choices=[]
        for r in sorted(valid,key=lambda z:(z['complexity'],-self.memory.get(json.dumps(z['program']),0),z['program'])):
            try:pred=apply(test,r['program'])
            except (ValueError,TypeError,IndexError,RecursionError):continue
            table=np.array([r['mapping'].get(i,i) for i in range(10)])
            result=[table[g].tolist() for g in pred]
            if any(c['output']==result for c in choices):continue
            choices.append(dict(**r,output=result))
        if choices and choices[0]['program'] and (len(choices)==1 or choices[0]['complexity']<choices[1]['complexity']):
            key=json.dumps(choices[0]['program'])
            self.memory[key]=self.memory.get(key,0)+1
        best=min(log,key=lambda z:z['loss'])
        return dict(invented=len(invented),local_rules=rules,features=facts,attempted=attempted,executed=len(log),exact=len(valid),calls=calls,
                    closest=best,residual=discrepancy(apply(xs,best['program']),ys),choices=choices)
