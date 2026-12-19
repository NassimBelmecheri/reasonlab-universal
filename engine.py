"""Domain-independent Python function repair and synthesis."""
import ast, json, os, sys, tempfile, subprocess, urllib.request, difflib, argparse
from pathlib import Path

def execute(code,inputs):
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as output:
        try:
            proc=subprocess.run([sys.executable,'-IS',str(Path(__file__).resolve().with_name('worker.py'))],
                cwd=root,env={},input=json.dumps(dict(code=code,inputs=inputs)).encode(),
                stdout=output,stderr=subprocess.DEVNULL,timeout=4)
            if proc.returncode:return {'error':f'worker exit {proc.returncode}'}
            output.seek(0)
            r=json.loads(output.read(524288))
            if isinstance(r,dict) and isinstance(r.get('values'),list) and len(r['values'])==len(inputs):
                return {'values':r['values']}
            return {'error':'invalid result' if not isinstance(r,dict) else str(r.get('error'))[:250]}
        except (ValueError,RecursionError,subprocess.TimeoutExpired) as e:
            return {'error':type(e).__name__}

def key(x):return json.dumps(x,sort_keys=True,allow_nan=False)

def variants(code):
    try: tree=ast.parse(code)
    except SyntaxError:return
    swaps={ast.Lt:ast.LtE,ast.Gt:ast.GtE,ast.Eq:ast.NotEq,ast.Add:ast.Sub,
           ast.Mult:ast.FloorDiv,ast.And:ast.Or,ast.Is:ast.IsNot}
    swaps.update({v:k for k,v in swaps.items()})
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and type(n.value)==int:
            old=n.value
            for n.value in (old-1,old+1):
                yield ast.unparse(tree)
            n.value=old
        if isinstance(n,ast.Name) and n.id in ('min','max','any','all'):
            old=n.id
            n.id=dict(min='max',max='min',any='all',all='any')[old]
            yield ast.unparse(tree)
            n.id=old
        ops=n.ops if isinstance(n,ast.Compare) else [getattr(n,'op',None)]
        for i,op in enumerate(ops):
            if type(op) in swaps:
                if isinstance(n,ast.Compare):n.ops[i]=swaps[type(op)]()
                else:n.op=swaps[type(op)]()
                yield ast.unparse(tree)
                if isinstance(n,ast.Compare):n.ops[i]=op
                else:n.op=op

def chat(packet,cap):
    url=os.environ['REASONLAB_CHAT_URL']
    if not url.startswith(('https://','http://127.0.0.1:')):raise ValueError('HTTPS required')
    prompt=('Write a general Python solve(x) for JSON inputs. Return Python source only. '
            'Use pure functions, no files or network. Preloaded imports available via import: '
            'math, itertools, collections, re, functools, heapq, bisect, statistics. '
            'Infer reusable rules. Fix the failing example without hardcoding cases.')
    data=dict(model=os.environ['REASONLAB_MODEL'],max_tokens=cap,
              messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(packet))])
    req=urllib.request.Request(url,json.dumps(data).encode(),{'Content-Type':'application/json',
        'Authorization':'Bearer '+os.environ['REASONLAB_API_KEY']})
    with urllib.request.urlopen(req,timeout=90) as f:r=json.load(f)
    code=r['choices'][0]['message']['content'].strip()
    if code.startswith('```'):code=code.partition('\n')[2].rsplit('```',1)[0]
    return code,r.get('usage')

def solve(
    spec,
    provider=None,
    budget=3072,
    limit=24,
    bank=(),
    library=None,
    controller=None,
):
    examples=spec['examples']
    if not examples:raise ValueError('examples required')
    if library is not None:
        bank=list(bank)+library.sources(spec.get('goal',''),language='python',limit=4)
    trace=[]; calls=[]; seen=set(); best=None; search_order=[]
    def check(code,source):
        nonlocal best
        if not code or code in seen or len(code)>24000:return False
        seen.add(code)
        r=execute(code,[e['input'] for e in examples])
        failed=[]
        if 'error' in r:
            failed=list(range(len(examples)))
            feedback=r
        else:
            failed=[i for i,v in enumerate(r['values']) if key(v)!=key(examples[i]['output'])]
            feedback={} if not failed else dict(index=failed[0],actual=r['values'][failed[0]])
        row=dict(source=source,code=code,failed=failed,feedback=feedback)
        trace.append(row)
        if best is None or len(failed)<len(best['failed']):best=row
        return not failed
    initial=spec.get('code','')
    def search():
        if check(initial,'original'):return

        def local(code):
            for i,c in enumerate(variants(code)):
                if i>=limit:break
                if check(c,'mutation'):return True

        def use_memory():
            return any(check(code,'memory') for code in list(bank)[:4])

        def use_mutations():
            return bool(initial and local(initial))

        def use_model():
            left=budget
            for turn in range(3):
                if not provider or left<=0:return False
                cap=min(left,1024);left-=cap
                packet=dict(goal=spec['goal'],examples=examples,original=initial,
                            best=best,last=trace[-1] if trace and trace[-1]!=best else None)
                try:code,usage=provider(packet,cap)
                except Exception as e:
                    calls.append(dict(error=type(e).__name__));return False
                calls.append(dict(cap=cap,usage=usage))
                if check(code,'model') or local(code):return True
            return False

        actions={'memory':use_memory,'mutation':use_mutations,'model':use_model}
        names=['memory','mutation','model']
        if controller is not None:
            names=controller.order(
                names,
                {'memory':0,'mutation':limit,'model':budget},
            )
        search_order.extend(names)
        for name in names:
            if actions[name]():return
    search()
    passed=bool(best and not best['failed'])
    result=dict(passed=passed,trace=trace,calls=calls,search_order=search_order)
    if passed:
        code=best['code']
        result.update(code=code,source=best['source'],patch=''.join(difflib.unified_diff(
            (initial.rstrip()+'\n' if initial else '').splitlines(True),(code.rstrip()+'\n').splitlines(True),
            fromfile='a/solution.py' if initial else '/dev/null',tofile='b/solution.py')))
        if library is not None:
            abstraction_id=library.remember_code(
                goal=spec.get('goal',''),
                source=code,
                name='solve',
                tags=['function',result['source']],
                persist=False,
            )
            result['abstraction_id']=abstraction_id
            if spec.get('holdout_passed') is True:
                library.promote(
                    abstraction_id,
                    validation_passed=True,
                    holdout_passed=True,
                    evidence={'source':result['source']},
                )
            else:
                library.save()
    if controller is not None:
        strategy=result.get('source','unsolved')
        controller.update(
            strategy,
            reward=1.0 if passed else 0.0,
            cost=sum(float(call.get('cap',0)) for call in calls),
            success=passed,
        )
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('spec',type=Path)
    a.add_argument('--model',action='store_true')
    a.add_argument('--budget',type=int,default=3072)
    a.add_argument('--bank',type=Path)
    a.add_argument('--output',type=Path,default=Path('result.json'))
    args=a.parse_args()
    task=json.loads(args.spec.read_text())
    bank=json.loads(args.bank.read_text()) if args.bank and args.bank.exists() else []
    result=solve(task,chat if args.model else None,args.budget,bank=bank)
    args.output.write_text(json.dumps(result,indent=2))
    if result['passed']:
        if args.bank:args.bank.write_text(json.dumps(list(dict.fromkeys([result['code']]+bank))[:50]))
        print(result['patch'])
    else:sys.exit('Unsolved. See '+str(args.output))
