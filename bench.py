import json,sys,argparse,random
from pathlib import Path
from engine import solve,execute,key,chat
from copilot_adapter import CopilotCLI

def grade(r,tests):
    if not r['passed']:return False
    r['prediction']=execute(r['code'],[e['input'] for e in tests])
    return key(r['prediction'].get('values'))==key([e['output'] for e in tests])

def evaluate(folder,provider,budget,baseline,limit=None,seed=None):
    rows=[]
    paths=sorted(folder.glob('*.json'))
    if seed is not None:
        random.Random(seed).shuffle(paths)
    if limit is not None:
        paths=paths[:limit]
    if baseline:
        from plugin.arc import Search
    for p in paths:
        task=json.loads(p.read_text())
        spec=dict(goal='Infer one common transformation of nested integer lists.',examples=task['train'])
        if provider:
            r=solve(spec,provider,budget)
        else:
            spec['code']=Path('proposals',p.stem+'.py').read_text()
            r=solve(spec,limit=0)
            r['mode']='assistant proposal replay'
        r['id']=p.stem
        r['correct']=grade(r,task['test'])
        if baseline:
            cs=Search().solve(task['train'],[e['input'] for e in task['test']])['choices']
            r['baseline']=bool(cs and cs[0]['output']==[e['output'] for e in task['test']])
        rows.append(r)
        print(p.stem,r.get('baseline'),r['passed'],r['correct'],flush=True)
    return rows

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--live',type=Path,help='directory of labeled evaluation JSON files')
    a.add_argument('--budget',type=int,default=3072)
    a.add_argument('--baseline',action='store_true')
    a.add_argument('--cli',action='store_true',help='use Copilot CLI instead of REASONLAB_CHAT_URL')
    a.add_argument('--model',default='mai-code-2-flash')
    a.add_argument('--reasoning-effort',default='low')
    a.add_argument('--timeout',type=int,default=180)
    a.add_argument('--limit',type=int)
    a.add_argument('--seed',type=int)
    a.add_argument('--out',type=Path)
    args=a.parse_args()
    adapter=None
    if args.live and args.cli:
        adapter=CopilotCLI(
            model=args.model,
            cwd=Path.cwd(),
            usage_dir=Path('.reasonlab')/'usage',
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
        )
        provider=adapter.engine_provider()
    else:
        provider=chat if args.live else None
    rows=evaluate(
        args.live or Path('data'),
        provider,
        args.budget,
        args.baseline,
        args.limit,
        args.seed,
    )
    name=args.out or ('live.json' if args.live else 'replay.json')
    Path(name).write_text(json.dumps(rows,indent=2))
    print(sum(r['correct'] for r in rows),'/',len(rows))
    if adapter is not None:
        print(json.dumps({'usage':adapter.total_usage},indent=2))
