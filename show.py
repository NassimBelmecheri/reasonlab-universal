from pathlib import Path
import json
def s(g):return '/'.join(''.join(map(str,r)) for r in g)
for p in sorted(Path('data').glob('*.json')):
 t=json.loads(p.read_text())
 print(p.stem)
 for e in t['train']:print(s(e['input']),s(e['output']))
 for e in t['test']:print('?',s(e['input']))
