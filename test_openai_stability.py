import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from openai_stability import (Budget, CONDITIONS, EFFORTS, CAP, MODEL, forecast_request,
                             tv, wilson, analyze)
from one_shot_tree import action_request, root_board, save

CASE=dict(fen='r5k1/p6p/1pp1p1p1/3pBr2/3P1Pbq/2P1P1Q1/PP4K1/R3R3 b - - 7 27',history=['f5h5'])


class StabilityTests(unittest.TestCase):
    def test_matched_states_exact_actor_prompts_and_no_conflicting_tree_instruction(self):
        fens=[]
        for effort in EFFORTS:
            request,nodes=forecast_request(root_board(CASE),effort)
            prompt=request['input'][0]['content']
            self.assertEqual(set(nodes),set(CONDITIONS))
            self.assertNotIn('do not construct a tree',prompt)
            for node in nodes.values():
                self.assertIn(action_request(node,MODEL,effort,CAP)['input'][0]['content'],prompt)
            fens.append([n.fen() for n in nodes.values()])
        self.assertTrue(all(x==fens[0] for x in fens))

    def test_metrics_and_uncertainty_at_boundary(self):
        self.assertEqual(tv({'a':1},{'b':1}),1)
        self.assertAlmostEqual(tv({'a':.6,'b':.4},{'a':.8,'b':.2}),.2)
        lo,hi=wilson(10,10)
        self.assertLess(lo,.73)
        self.assertAlmostEqual(hi,1)
        self.assertGreater(wilson(0,10)[1],.27)

    def test_analysis_retains_zero_count_legal_actions(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            for i in range(3):
                folder=out/'forecasts'/'low'/str(i)
                save(folder/'summary.json',dict(valid=True))
                save(folder/'prediction.json',dict(nodes={c:dict(probabilities={'a':1.,'b':0.}) for c in CONDITIONS}))
            for i in range(10):
                save(out/'samples'/'low'/CONDITIONS[0]/f'{i:03d}'/'summary.json',dict(valid=True,move='a'))
            save(out/'samples'/'low'/CONDITIONS[0]/'010'/'summary.json',dict(valid=False,status='budget_skipped'))
            result=analyze(out,bootstrap=10)
            self.assertEqual(result['forecast_repeatability']['low']['mean_pairwise_tv'],0)
            row=result['sampling'][0]
            self.assertGreater(row['marginal_wilson95']['b'][1],.27)
            self.assertEqual(row['tv_to_forecasts'],[0,0,0])
            self.assertEqual(row['attempts'],10)
            self.assertEqual(row['budget_skipped'],1)
            self.assertEqual(row['failures'],0)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_reservations_wait_then_reuse_actual_usage(self):
        with tempfile.TemporaryDirectory() as temp:
            budget=Budget(100,Path(temp)/'budget.json')
            self.assertTrue(await budget.acquire(80))
            pending=asyncio.create_task(budget.acquire(80))
            await asyncio.sleep(0)
            self.assertFalse(pending.done())
            await budget.release(80,20)
            self.assertTrue(await pending)
            await budget.release(80,None)
            self.assertFalse(await budget.acquire(1))
            self.assertEqual(budget.charged,100)
            self.assertEqual(budget.reported,20)


if __name__=='__main__':unittest.main()
