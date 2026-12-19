"""One-shot coding vs verified repair from the same first response."""
from pathlib import Path
import argparse,json
from engine import chat,solve,execute,key
from copilot_adapter import CopilotCLI

def pair(task,provider,budget):
    spec=dict(goal='Infer one common transformation of nested integer lists.',examples=task['train'])
    attempts=[]
    def record(packet,cap):
        code,usage=provider(packet,cap)
        attempts.append(code)
        return code,usage
    r=solve(spec,record,budget)
    def score(code):
        if not code:return False
        got=execute(code,[e['input'] for e in task['test']])
        return key(got.get('values'))==key([e['output'] for e in task['test']])
    return dict(first=score(attempts[0] if attempts else None),verified=score(r.get('code')),run=r)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--budget',type=int,default=3072)
    a.add_argument('--out',type=Path,default=Path('paired.jsonl'))
    a.add_argument('--cli',action='store_true')
    a.add_argument('--model',default='mai-code-2-flash')
    a.add_argument('--reasoning-effort',default='low')
    args=a.parse_args()
    adapter=CopilotCLI(
        model=args.model,
        cwd=Path.cwd(),
        usage_dir=Path('.reasonlab')/'usage',
        reasoning_effort=args.reasoning_effort,
    ) if args.cli else None
    provider=adapter.engine_provider() if adapter else chat
    with args.out.open('x') as out:
        for path in sorted(args.folder.glob('*.json')):
            row=pair(json.loads(path.read_text()),provider,args.budget)
            print(json.dumps(dict(id=path.stem,**row)),file=out,flush=True)
            print(path.stem,row['first'],row['verified'])
    if adapter:
        print(json.dumps({'usage':adapter.total_usage},indent=2))
