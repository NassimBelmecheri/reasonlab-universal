"""Small deterministic repair checks. Each case has two public and two extra tests."""
from engine import solve,execute
from bench import grade
from pathlib import Path
import json
cases=[
 ('Adults include age 18','x > 18',[(18,True),(17,False),(19,True),(0,False)]),
 ('Take the last element','x[0]',[([2,4],4),([9],9),([1,3,7],7),(['a','b'],'b')]),
 ('Clamp negative numbers to zero','min(0,x)',[(-3,0),(5,5),(0,0),(19,19)]),
 ('All flags must be set','any(x)',[([True,False],False),([True],True),([],True),([False],False)]),
 ('Sum up to and including n','sum(range(x+0))',[(3,6),(0,0),(10,55),(1,1)]),
 ('Return first minus second','x[0]+x[1]',[([4,3],1),([1,7],-6),([0,2],-2),([5,-1],6)]),
 ('Keep numbers strictly below 4','[i for i in x if i<=4]',[([3,4,5],[3]),([],[]),([4],[]),([-2,0],[-2,0])]),
 ('Require both conditions','x[0] or x[1]',[([True,False],False),([True,True],True),([False,True],False),([False,False],False)]),
 ('Count nonzero items','sum(i==0 for i in x)',[([1,2,0],2),([],0),([0],0),([-1,1],2)]),
 ('Remove duplicates in order','sorted(set(x))',[([4,2,4],[4,2]),([],[]),([2,1],[2,1]),([9,9],[9])])]
if __name__=='__main__':
    rows=[]
    for goal,expr,pairs in cases:
        examples=[dict(input=x,output=y) for x,y in pairs]
        spec=dict(goal=goal,code='def solve(x):\n    return '+expr+'\n',examples=examples[:2])
        if not rows:Path('example.json').write_text(json.dumps(spec,indent=2))
        r=solve(spec)
        r.update(task=spec,held_out=examples[2:],correct=grade(r,examples[2:]))
        rows.append(r)
        print(goal,r['passed'],r['correct'])
    Path('coding.json').write_text(json.dumps(rows,indent=2))
