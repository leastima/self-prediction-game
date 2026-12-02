import copy
import unittest
import chess
from qwen_budget_tree_experiment import forecast_request,actor_request
from qwen38_forecast_pilot import prepare_request,MODEL
from qwen38_budget_sampling import vary_budget,extract_shared,matched_actor,evaluate,SELECTED


class Qwen38BudgetTests(unittest.TestCase):
    def setUp(self):
        self.board=chess.Board()
        self.shared='PREVIOUS EPISODE: fixed external reference, no sampled actions.'
        self.request=prepare_request(forecast_request({'condition':self.board},self.shared,2048),0)

    def test_only_forecast_budget_changes(self):
        before=copy.deepcopy(self.request)
        for budget in [512,2048,8192,16384]:
            changed=vary_budget(self.request,budget)
            self.assertEqual(changed['messages'],before['messages'])
            self.assertIn('native thinking_token_budget 2048',changed['messages'][0]['content'])
            self.assertEqual(changed['seed'],before['seed'])
            changed['extra_body']['thinking_token_budget']=2048
            self.assertEqual(changed,before)
        self.assertEqual(self.request,before)

    def test_actual_actor_matches_frozen_description(self):
        self.assertEqual(extract_shared(self.request),self.shared)
        actual=matched_actor(self.board,'condition',101,self.request)
        expected=actor_request(self.board,101,self.shared,'condition');expected['model']=MODEL
        self.assertEqual(actual,expected)
        self.assertEqual(actual['extra_body']['thinking_token_budget'],2048)
        self.assertNotIn('probabilities',actual['messages'][0]['content'])
        with self.assertRaises(ValueError):matched_actor(self.board,'wrong_condition',101,self.request)

    def test_invalid_forecast_never_gets_primary_tv(self):
        row=dict(thinking_tokens=511,all_five_valid=False,
                 checks={c:dict(valid=False,probability_sum=.5) for c in SELECTED},
                 prediction=dict(nodes={c:dict(probabilities={'a':.5,'b':0}) for c in SELECTED}))
        samples={c:[dict(valid=True,move='a')]*20 for c in SELECTED}
        report=evaluate({512:{1:row}},samples,20)['forecasts'][0]
        self.assertIsNone(report['primary_mean_tv'])
        self.assertTrue(all(b['tv'] is None for b in report['branches']))

    def test_primary_mean_uses_complete_shared_panel(self):
        row=dict(thinking_tokens=2047,all_five_valid=True,
                 checks={c:dict(valid=True,probability_sum=1) for c in SELECTED},
                 prediction=dict(nodes={c:dict(probabilities={'a':.7,'b':.3}) for c in SELECTED}))
        samples={c:[dict(valid=True,move='a')]*20 for c in SELECTED}
        result=evaluate({2048:{2:row}},samples,20)['forecasts'][0]
        self.assertAlmostEqual(result['primary_mean_tv'],.3)
        result=evaluate({2048:{2:row}},samples,40)['forecasts'][0]
        self.assertIsNone(result['primary_mean_tv'])


if __name__=='__main__':unittest.main()
