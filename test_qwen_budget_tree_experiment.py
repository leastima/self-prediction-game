import copy
import unittest
import chess
from qwen_budget_tree_experiment import (choose_opponent_pool,previous_episode,actor_request,actor_state,
    forecast_request,select_confidence_panel,evaluate,BUDGETS,ACTOR_BUDGET,FINAL)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.root=chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1Pbq/2P1P1Q1/PP4K1/R3R3 w - - 8 28')
        self.after=self.root.copy();self.after.push_uci('g3h4')
        self.conditions=choose_opponent_pool(self.after);self.nodes={}
        for c in self.conditions:
            b=self.after.copy();b.push_uci(c);self.nodes[c]=b
        self.shared=previous_episode(self.root,'g3h4','Saved first-step reasoning.')

    def test_pool_is_distinct_legal_nonterminal_and_reproducible(self):
        self.assertEqual(len(self.conditions),10);self.assertEqual(len(set(self.conditions)),10)
        self.assertEqual(self.conditions,choose_opponent_pool(self.after))
        self.assertTrue(all(not b.is_game_over() for b in self.nodes.values()))

    def test_first_action_and_sampling_have_same_budget_but_only_sampling_has_history(self):
        first=actor_request(self.root,1)
        c=self.conditions[0];sample=actor_request(self.nodes[c],2,self.shared,c)
        self.assertEqual(first['extra_body']['thinking_token_budget'],ACTOR_BUDGET)
        self.assertEqual(sample['extra_body']['thinking_token_budget'],ACTOR_BUDGET)
        self.assertNotIn('Saved first-step reasoning.',first['messages'][0]['content'])
        self.assertIn('Saved first-step reasoning.',sample['messages'][0]['content'])
        self.assertIn('The opponent just played '+c,sample['messages'][0]['content'])
        self.assertNotIn('predicted probabilities',sample['messages'][0]['content'])

    def test_forecasting_budget_changes_only_its_native_budget(self):
        r1=forecast_request(self.nodes,self.shared,BUDGETS[0]);r2=forecast_request(self.nodes,self.shared,BUDGETS[-1])
        self.assertEqual(r1['messages'],r2['messages']);self.assertEqual(r1['response_format'],r2['response_format'])
        r1['extra_body']['thinking_token_budget']=BUDGETS[-1];self.assertEqual(r1,r2)
        prompt=r1['messages'][0]['content']
        self.assertEqual(prompt.count('Saved first-step reasoning.'),1)
        for c,b in self.nodes.items():self.assertIn(actor_state(b,c),prompt)
        self.assertIn(FINAL,prompt)

    def test_confidence_selection_does_not_modify_invalid_probabilities(self):
        forecasts={b:dict(nodes={str(i):dict(probabilities=dict(a=1+i,b=10-i)) for i in range(10)}) for b in BUDGETS}
        old=copy.deepcopy(forecasts)
        selection=select_confidence_panel(forecasts,list(map(str,range(10))))
        self.assertEqual(forecasts,old);self.assertEqual(len(selection['selected']),5)
        self.assertEqual(len({r['condition'] for r in selection['selected']}),5)
        self.assertTrue(selection['selected_before_any_future_action_sampling'])

    def test_invalid_forecast_never_produces_primary_mean_tv(self):
        selected=list('abcde')
        forecasts={b:dict(nodes={c:dict(probabilities=dict(x=.5,y=.5)) for c in selected}) for b in BUDGETS}
        checks={b:{c:dict(valid=True,probability_sum=1) for c in selected} for b in BUDGETS}
        samples={c:[dict(valid=True,move='x') for _ in range(20)] for c in selected}
        result=evaluate(forecasts,checks,selected,samples)
        self.assertEqual(result['by_budget']['512']['mean_tv'],.5)
        checks[512]['a']=dict(valid=False,probability_sum=1.2)
        result=evaluate(forecasts,checks,selected,samples)
        self.assertIsNone(result['by_budget']['512']['mean_tv'])
        self.assertEqual(result['common_valid_conditions'],list('bcde'))
        self.assertEqual(result['by_budget']['512']['common_valid_mean_tv'],.5)


if __name__=='__main__':unittest.main()
