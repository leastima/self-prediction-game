import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import chess
from qwen_planned_branches import plan_request,validate_plan,run


class PlannedBranchesTests(unittest.TestCase):
    def setUp(self):
        self.root=chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1Pbq/2P1P1Q1/PP4K1/R3R3 w - - 8 28')
        self.plan=dict(move_now='g3h4',opponent_replies=['g4f3','g4h3','h5h4','a7a5','a7a6'])

    def test_engine_updates_each_branch_independently(self):
        after,nodes=validate_plan(self.root,self.plan)
        self.assertEqual(after.piece_at(chess.H4),chess.Piece(chess.QUEEN,chess.WHITE))
        self.assertEqual(nodes['h5h4'].piece_at(chess.H4),chess.Piece(chess.ROOK,chess.BLACK))
        self.assertEqual(nodes['a7a5'].piece_at(chess.H4),chess.Piece(chess.QUEEN,chess.WHITE))

    def test_illegal_or_duplicate_replies_rejected(self):
        for replies in [['h4h1']+self.plan['opponent_replies'][1:],['a7a5']*5]:
            with self.assertRaises(ValueError):validate_plan(self.root,dict(move_now='g3h4',opponent_replies=replies))

    def test_initial_schema_and_fixed_budget(self):
        request=plan_request(self.root)
        self.assertEqual(request['extra_body']['thinking_token_budget'],2048)
        self.assertIn('ENGINE-VERIFIED TRANSITIONS',request['messages'][0]['content'])
        alternatives=request['response_format']['json_schema']['schema']['anyOf']
        self.assertEqual(len(alternatives),self.root.legal_moves.count())
        for alt in alternatives:
            self.assertEqual(set(alt['required']),{'move_now','opponent_replies'})
            move=alt['properties']['move_now']['enum'][0]
            after=self.root.copy();after.push_uci(move)
            replies=alt['properties']['opponent_replies']['items']['enum']
            self.assertEqual(set(replies),{m.uci() for m in after.legal_moves})
            if move=='g3h4':self.assertNotIn('h4h3',replies)

    def test_two_calls_only_even_when_forecast_is_valid(self):
        calls=[]
        async def fake(client,request,folder,tokenizer):
            folder.mkdir();calls.append(request)
            if folder.name=='initial_plan':data=self.plan
            else:
                self.assertIn('first-step history',request['messages'][0]['content'])
                _,nodes=validate_plan(self.root,self.plan)
                data=dict(nodes={c:dict(probabilities={m.uci():float(i==0) for i,m in enumerate(b.legal_moves)}) for c,b in nodes.items()})
            (folder/'parsed.json').write_text(json.dumps(data));(folder/'reasoning.txt').write_text('first-step history')
            return dict(completed=True,budget_verified=True,reasoning_tokens_before_end=100)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with patch('qwen_planned_branches.call_once',fake):asyncio.run(run(None,self.root,out,None))
            result=json.loads((out/'results.json').read_text())
            self.assertEqual(result['status'],'valid_forecast');self.assertEqual(result['sampling_calls'],0)
            self.assertEqual(len(calls),2);self.assertFalse((out/'sampling').exists())


if __name__=='__main__':unittest.main()
