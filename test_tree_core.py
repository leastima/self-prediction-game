import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import chess
from tree_core import *

class FakeResponse:
    def __init__(self,text): self.output_text=text
    def model_dump(self,mode=None):
        return dict(status='completed',model='FAKE-OFFLINE',usage=dict(input_tokens=10,output_tokens=20,
                    total_tokens=30,output_tokens_details=dict(reasoning_tokens=5)))

class FakeClient:
    def __init__(self,folder): self.responses=self; self.folder=Path(folder); self.count=0
    async def create(self,**req):
        self.count+=1
        prompt=req['input']
        board=chess.Board(prompt.split('FEN: ')[1].split('\n')[0])
        moves=sorted(m.uci() for m in board.legal_moves)
        if req['instructions']==ACT_SYSTEM:
            assert (self.folder/'frozen_trees.json').exists(), 'Actor before freeze!'
            assert 'probabilities' not in prompt and 'forecast' not in prompt
            text=moves[0]
        else:
            index={'low':0,'medium':1,'high':2}[req['reasoning']['effort']] % len(moves)
            probs={m:0.1/len(moves) for m in moves}; probs[moves[index]]+=0.9
            text=json.dumps({'probabilities':probs})
        return FakeResponse(text)

class Tests(unittest.TestCase):
    def test_scoring(self):
        self.assertAlmostEqual(proper_scores({'a':.7,'b':.3},'a')['brier'],.18)
        self.assertAlmostEqual(proper_scores({'a':.7,'b':.3},'b')['brier'],.98)
        self.assertAlmostEqual(proper_scores({'a':.7,'b':.3},'b')['nll'],-math.log(.3))
        self.assertEqual(proper_scores({'a':1},'x')['brier'],2)

    def test_validation(self):
        for text in ['{"probabilities":{"a":0.2}}','{"probabilities":{"a":NaN,"b":0}}',
                     '{"probabilities":{"a":true,"b":0}}']:
            with self.assertRaises(ValueError): parse_distribution(text,['a','b'])
        p,total=parse_distribution('{"probabilities":{"a":0.6,"b":0.3}}',['a','b'])
        self.assertAlmostEqual(total,.9)
        self.assertAlmostEqual(p['a'],2/3)

    def test_history(self):
        board=root_board(CASE)
        self.assertEqual(board.fen(),'r2qrk2/pb1n1ppB/1p1ppP1p/2p5/2PP3B/P1P5/2Q2PPP/R3K2R w KQ - 3 16')
        self.assertEqual(len(board.move_stack),2)
        move=sorted(m.uci() for m in board.legal_moves)[0]
        after=advance(board,move)
        self.assertEqual(after.turn,board.turn)
        self.assertEqual(len(after.move_stack),4)

    def test_full_offline_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg=Config(run_dir=folder,depth=2,branches=1,rollout_repeats=2,conditional_repeats=1,token_limit=1000000)
            client=FakeClient(folder)
            trees,samples,conditional=asyncio.run(run_experiment(client,cfg,[CASE]))
            self.assertEqual(len(samples),6)
            tree=trees[0]
            for p,a in pairs(cfg):
                for h in (1,2): self.assertAlmostEqual(sum(path_distribution(tree,p,a,h).values()),1)
            # Pruned root actions remain their own UNEXPANDED categories with original probability.
            root=tree['nodes'][0]
            pruned=next(m for m in root['predictions']['low|low'][0]['probs'] if m not in root['expand'])
            actual=dict(steps=[dict(status='ok',move=pruned),dict(status='ok',move='unused')])
            self.assertEqual(observed_category(tree,actual,2),(pruned,'UNEXPANDED'))
            rows=evaluate(trees,samples)
            self.assertEqual(len(rows),5*2*2)
            self.assertTrue(all(0<=r['brier']<=2+1e-8 for r in rows))
            self.assertTrue(evaluate_conditional(trees,conditional))
            before=client.count
            asyncio.run(run_experiment(client,cfg,[CASE]))
            self.assertEqual(client.count,before,'Resume must not resample')
            self.assertEqual(sum(r['total_tokens'] for r in usage_records(cfg)),before*30)

    def test_terminal(self):
        case=dict(id='mate',fen='7k/6Q1/6K1/8/8/8/8/8 b - - 0 1',history=[])
        with tempfile.TemporaryDirectory() as folder:
            cfg=Config(run_dir=folder,mode='prediction',rollout_repeats=1)
            client=FakeClient(folder)
            trees,samples,_=asyncio.run(run_experiment(client,cfg,[case]))
            self.assertEqual(client.count,0)
            for r in evaluate(trees,samples):
                self.assertEqual(r['brier'],0)
                self.assertEqual(r['action_eligible'],0)

    def test_unpruned_tree_includes_zero_mass_branches(self):
        class ZeroMassClient(FakeClient):
            async def create(self,**req):
                response=await super().create(**req)
                if req['instructions']!=ACT_SYSTEM:
                    moves=list(json.loads(response.output_text)['probabilities'])
                    response.output_text=json.dumps({'probabilities':{m:int(i==0) for i,m in enumerate(moves)}})
                return response
        with tempfile.TemporaryDirectory() as folder:
            cfg=Config(run_dir=folder,efforts=('low',),fixed='low',mode='prediction',depth=2,
                       branches=None,rollout_repeats=2,conditional_repeats=0,token_limit=1000000,concurrency=3)
            client=ZeroMassClient(folder)
            trees,samples,conditional=asyncio.run(run_experiment(client,cfg,[CASE]))
            tree=trees[0]; board=root_board(CASE)
            legal={m.uci() for m in board.legal_moves}
            self.assertEqual(set(tree['nodes'][0]['expand']),legal)
            self.assertEqual(len(tree['nodes']),1+len(legal))
            dist=path_distribution(tree,'low','low',2)
            expected={(first,second.uci()) for first in legal for second in advance(board,first).legal_moves}
            self.assertEqual(set(dist),expected)
            self.assertTrue(any(p==0 for p in dist.values()))
            self.assertAlmostEqual(sum(dist.values()),1)
            self.assertTrue(all(r['covered'] and abs(r['represented_mass']-1)<1e-12 for r in evaluate(trees,samples)))
            self.assertEqual(conditional,[])
            before=client.count
            asyncio.run(run_experiment(client,cfg,[CASE]))
            self.assertEqual(client.count,before)

    def test_twenty_single_actions_do_not_score_an_unobserved_second_action(self):
        class CheckedClient(FakeClient):
            async def create(self,**req):
                if req['instructions']==ACT_SYSTEM:
                    assert (self.folder/'tree_checked.json').exists(), 'Sampling before tree export/validation'
                return await super().create(**req)
        for prediction_depth in (1,2):
            with self.subTest(prediction_depth=prediction_depth), tempfile.TemporaryDirectory() as folder:
                cfg=Config(run_dir=folder,efforts=('low',),fixed='low',mode='prediction',
                           depth=prediction_depth,branches=None,rollout_depth=1,rollout_repeats=20,
                           conditional_repeats=0,token_limit=1000000,concurrency=3)
                def checkpoint(trees):
                    dist=path_distribution(trees[0],'low','low',prediction_depth)
                    self.assertFalse(any('UNEXPANDED' in p for p in dist))
                    save(Path(folder)/'tree_checked.json',{'paths':len(dist)})
                trees,samples,_=asyncio.run(run_experiment(CheckedClient(folder),cfg,[CASE],on_tree_frozen=checkpoint))
                self.assertEqual(len(samples),20)
                self.assertTrue(all(len(s['steps'])==1 for s in samples))
                self.assertEqual(len({s['steps'][0]['call_id'] for s in samples}),20)
                rows=evaluate(trees,samples)
                self.assertEqual(len(rows),20)
                self.assertEqual({r['h'] for r in rows},{1})
                self.assertTrue(all(r['covered'] for r in rows))

if __name__=='__main__': unittest.main()
