"""Portable grid expression trees. All arguments are data, never Python."""
import json
from collections import Counter
from functools import lru_cache
import numpy as np
from .arc import components, box, grid

FEATURES = "largest smallest unique_shape repeated_shape aligned_row aligned_col isolated touches encloses inside leftmost topmost border singleton".split()

@lru_cache(maxsize=256)
def scene(shape, raw):
    g = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    groups = components(g, 0)
    if len(groups)>100:
        return []
    rect = [box(o) for o in groups]
    forms = [tuple(sorted((int(y)-a,int(x)-b) for y,x in o))
             for o,(a,b,_,_) in zip(groups,rect)]
    freq = Counter(forms)
    out=[]
    for i,(o,(a,b,c,d)) in enumerate(zip(groups,rect)):
        flags = set()
        if len(o)==len(groups[0]): flags.add('largest')
        if len(o)==len(groups[-1]): flags.add('smallest')
        if len(o)==1: flags.add('singleton')
        if a==0 or b==0 or c==shape[0] or d==shape[1]: flags.add('border')
        if b==min(r[1] for r in rect): flags.add('leftmost')
        if a==min(r[0] for r in rect): flags.add('topmost')
        flags.add('unique_shape' if freq[forms[i]]==1 else 'repeated_shape')
        for j,(e,f,h,k) in enumerate(rect):
            if i==j: continue
            if a+c==e+h: flags.add('aligned_row')
            if b+d==f+k: flags.add('aligned_col')
            if a<e and b<f and c>h and d>k: flags.add('encloses')
            if e<a and f<b and h>c and k>d: flags.add('inside')
        for y,x in o:
            patch=g[max(0,y-1):y+2,max(0,x-1):x+2]
            if ((patch!=0)&(patch!=g[y,x])).any(): flags.add('touches')
        if 'touches' not in flags: flags.add('isolated')
        out.append((o,flags))
    return out

def objects(g):
    return scene(g.shape,g.tobytes())

def describe_objects(g):
    return [dict(color=int(g[o[0]]),box=box(o),area=len(o),relations=sorted(flags))
            for o,flags in objects(g)[:10]]

def require(ok):
    if not ok: raise ValueError('invalid grid program')

def evaluate(expr,g):
    fuel=64
    def visit(t,depth=0):
        nonlocal fuel
        fuel-=1
        require(fuel>=0 and depth<=10)
        if t=='X': return g
        if type(t)==int and 0<=t<=9: return np.uint8(t)
        require(type(t)==list and t and isinstance(t[0],str))
        op,*args=t
        if op=='feature_is':
            from .relations import features
            fields=features(g)
            require(len(args)==2 and type(args[0])==str and args[0] in fields and type(args[1])==int and 0<=args[1]<=900)
            return fields[args[0]]==args[1]
        if op=='select':
            require(1<=len(args)<=3 and all(a in FEATURES for a in args))
            h=np.zeros_like(g)
            for o,flags in objects(g):
                if flags.issuperset(args):h[tuple(zip(*o))]=g[o[0]]
            return h
        if op=='shift':
            require(len(args)==3 and all(type(a)==int and abs(a)<=30 for a in args[:2]))
            dy,dx=args[:2]
            h=grid(visit(args[2],depth+1))
            z=np.roll(h,(dy,dx),(0,1))
            if dy>0: z[:dy]=0
            if dy<0:z[dy:]=0
            if dx>0:z[:,:dx]=0
            if dx<0:z[:,dx:]=0
            return z
        if op=='repeat':
            require(len(args)==3 and type(args[0])==int and 1<=args[0]<=8)
            # Iterate a unary transformation over the seed.
            h=grid(visit(args[2],depth+1))
            for _ in range(args[0]):
                h=grid(unary(args[1],h))
            return h
        vs=[visit(v,depth+1) for v in args]
        if len(vs)==1:return grid(unary(op,grid(vs[0])))
        if op in ('hcat','vcat') and 2<=len(vs)<=5:
            return grid(np.concatenate([grid(v) for v in vs],axis=int(op=='hcat')))
        require(len(vs) in (2,3))
        if op=='where' and len(vs)==3:return grid(np.where(*vs))
        require(len(vs)==2)
        a,b=vs
        if op=='equal':return grid(np.equal(a,b))
        if op=='and':return grid(np.logical_and(a,b))
        if op=='or':return grid(np.logical_or(a,b))
        if op=='overlay':return grid(np.where(a,a,b))
        if op=='kron':
            require(all(i*j<=30 for i,j in zip(grid(a).shape,grid(b).shape)))
            return grid(np.kron(a,b))
        raise ValueError('unknown operator')
    return grid(visit(expr))

def unary(op,h):
    if op=='crop':
        pts=np.argwhere(h)
        require(len(pts))
        a,b,c,d=box(pts)
        return h[a:c,b:d]
    if op=='mask':return h!=0
    if op=='not':return h==0
    if op=='lr':return np.fliplr(h)
    if op=='ud':return np.flipud(h)
    if op=='transpose':return h.T
    if op=='rows':return np.repeat(h.max(1,keepdims=True),h.shape[1],axis=1)
    if op=='cols':return np.repeat(h.max(0,keepdims=True),h.shape[0],axis=0)
    if op=='dilate':
        p=np.pad(h,1)
        return np.maximum.reduce([p[1+y:1+y+len(h),1+x:1+x+h.shape[1]]
                                  for y,x in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]])
    raise ValueError('unknown unary')

def encode(expr):
    return '@'+json.dumps(expr,separators=(',',':'))

def compile_expr(name):
    require(len(name)<=1600)
    expr=json.loads(name[1:])
    def transform(g):
        return evaluate(expr,g)
    return transform

def size(e):
    return 1+sum(size(x) for x in e[1:]) if isinstance(e,list) else 1

SCHEMA="""You may also propose a NEW executable grid expression as an object {"expr":tree} within programs. A tree is "X" (input), color 0..9, or prefix JSON array [op,arg,...]. Unary ops mask,not,crop,lr,ud,transpose,dilate (cross max),rows,cols (broadcast max). Binary equal,and,or,overlay (first nonzero wins),kron. Also where(condition,yes,no), hcat/vcat(2-5 grids), shift(dy,dx,grid), repeat(n,unaryName,grid) up to 8. ["select",feature,...] retains objects satisfying all features. Components are 4-connected monochrome nonzero. Features: """+' '.join(FEATURES)
