import copy
import unittest
import chess
from supplement_experiment import assisted_request,assisted_tree,select_three,LOW_MOVE,LOW_CONDITIONS
from one_shot_tree import validate_tree,action_request


class AssistedForecastTests(unittest.TestCase):
    def setUp(self):
        self.board=chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1Pbq/2P1P1Q1/PP4K1/R3R3 w - - 8 28')

    def test_program_supplies_previously_missed_actions_and_exact_actor_prompt(self):
        request,nodes=assisted_request(self.board,LOW_MOVE,LOW_CONDITIONS)
        schema=request['text']['format']['schema']['properties']['nodes']['properties']
        self.assertEqual(set(schema),set(LOW_CONDITIONS))
        for condition,board in nodes.items():
            legal={m.uci() for m in board.legal_moves}
            self.assertIn('g2g3',legal)
            self.assertEqual(set(schema[condition]['properties']['probabilities']['properties']),legal)
            self.assertEqual(set(schema[condition]['properties']['probabilities']['required']),legal)
            self.assertIn(action_request(board,request['model'],'low',48000)['input'][0]['content'],request['input'][0]['content'])
        self.assertNotIn('f4f5',schema['g4f5']['properties']['probabilities']['properties'])
        with self.assertRaises(ValueError):assisted_request(self.board,LOW_MOVE,['a8a7'])

    def test_mapping_preserves_invalid_sums_without_repair(self):
        _,nodes=assisted_request(self.board,LOW_MOVE,LOW_CONDITIONS)
        prediction=dict(nodes={c:dict(probabilities={m.uci():float(i==0) for i,m in enumerate(b.legal_moves)}) for c,b in nodes.items()})
        tree,checks=assisted_tree(prediction,LOW_MOVE,nodes)
        self.assertTrue(all(c['valid'] for c in checks.values()))
        self.assertTrue(validate_tree(tree,self.board,full=True,opponent_limit=4)['valid'])
        c=LOW_CONDITIONS[0];m=next(iter(prediction['nodes'][c]['probabilities']))
        prediction['nodes'][c]['probabilities'][m]=0.8
        before=copy.deepcopy(prediction)
        tree,checks=assisted_tree(prediction,LOW_MOVE,nodes)
        self.assertFalse(checks[c]['valid'])
        self.assertEqual(prediction,before)
        self.assertEqual(next(e['probability'] for e in tree['opponent_replies'][0]['my_replies'] if e['move']==m),0.8)

    def test_selection_uses_forecast_only_and_returns_distinct_branches(self):
        tree=dict(opponent_replies=[dict(move=str(i),my_replies=[dict(probability=p),dict(probability=1-p)])
            for i,p in enumerate([.99,.6,.8,.7])])
        self.assertEqual(select_three(tree),['1','2','0'])
        with self.assertRaises(ValueError):select_three(dict(opponent_replies=tree['opponent_replies'][:2]))


if __name__=='__main__':unittest.main()
