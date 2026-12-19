"""Generate a reviewable diff for a standalone Python function within a larger file."""
import argparse,ast,difflib,json
from pathlib import Path
from engine import solve,chat

def repair(text,name,spec,provider=None,budget=3072):
    targets=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(targets)!=1:raise ValueError('Expected exactly one top-level function')
    fn=targets[0]
    if fn.decorator_list or len(fn.args.args)!=1 or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg:
        raise ValueError('Expected an undecorated one-argument function')
    fn.name='solve'
    original=ast.unparse(fn)
    r=solve(dict(spec,code=original),provider,budget)
    if not r['passed']:return r,None
    module=ast.parse(r['code'])
    if len(module.body)!=1 or not isinstance(module.body[0],ast.FunctionDef):
        raise ValueError('Review multi-definition proposal separately')
    fixed=module.body[0]
    if fixed.name!='solve' or fixed.decorator_list or ast.dump(fixed.args)!=ast.dump(fn.args):
        raise ValueError('Signature changed')
    fixed.name=name
    lines=text.splitlines(True)
    lines[fn.lineno-1:fn.end_lineno]=[ast.unparse(fixed)+'\n']
    result=''.join(lines)
    compile(result,'<patched>','exec')
    return r,result

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('path',type=Path)
    a.add_argument('function')
    a.add_argument('spec',type=Path)
    a.add_argument('--model',action='store_true')
    a.add_argument('--budget',type=int,default=3072)
    args=a.parse_args()
    file=args.path.resolve().relative_to(Path.cwd())
    text=file.read_text()
    r,result=repair(text,args.function,json.loads(args.spec.read_text()),chat if args.model else None,args.budget)
    if result is None:raise SystemExit('No passing repair')
    print(''.join(difflib.unified_diff(text.splitlines(True),result.splitlines(True),'a/'+str(file),'b/'+str(file))),end='')
