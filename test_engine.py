import unittest,json
from pathlib import Path
from engine import execute,solve
from repair import repair

class Checks(unittest.TestCase):
    def setUp(self):
        self.spec=json.loads(Path('example.json').read_text())
    def test_patch(self):
        r,text=repair(Path('sample.py').read_text(),'is_adult',self.spec)
        self.assertIn('x >= 18',text)
        self.assertIn('return x * 2',text)
        self.assertEqual(r['calls'],[])
    def test_model_repair(self):
        packets=[]
        def fake(packet,cap):
            packets.append(packet)
            return ('def solve(x):return False' if len(packets)==1 else 'def solve(x):return x>=18'),{}
        del self.spec['code']
        r=solve(self.spec,fake,budget=1200)
        self.assertTrue(r['passed'])
        self.assertEqual(packets[1]['best']['feedback']['index'],0)
        self.assertEqual([x['cap'] for x in r['calls']],[1024,176])
    def test_reuse(self):
        r=solve(self.spec,bank=['def solve(x):return x>=18'])
        self.assertEqual(r['source'],'memory')
    def test_block_files(self):
        self.assertIn('error',execute('def solve(x):return open("demo").read()',[1]))
    def test_import(self):
        self.assertEqual(execute('import math\ndef solve(x):return math.factorial(x)',[5])['values'],[120])
    def test_empty(self):
        with self.assertRaises(ValueError):solve({'examples':[]})
    def test_budget(self):
        self.assertFalse(solve(dict(self.spec,code=''),lambda *args: self.fail(),0)['passed'])
    def test_pair(self):
        from paired import pair
        def fake(packet,cap):
            self.assertNotIn('test',packet)
            return 'def solve(x):return x>18',{}
        r=pair(dict(train=self.spec['examples'],test=[dict(input=18,output=True)]),fake,1024)
        self.assertFalse(r['first'])
        self.assertTrue(r['verified'])
