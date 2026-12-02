import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import chess
from qwen_assisted import forecast_request
from supplement_experiment import assisted_tree, LOW_MOVE
from one_shot_tree import action_request, qwen_action_request, sample_action_panel


class QwenTests(unittest.TestCase):
    def setUp(self):
        self.board=chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1Pbq/2P1P1Q1/PP4K1/R3R3 w - - 8 28')

    def test_forecast_contains_exact_actor_inputs_and_complete_schema(self):
        request,nodes=forecast_request(self.board,42)
        prompt=request['messages'][0]['content']
        schema=request['response_format']['json_schema']['schema']['properties']['nodes']['properties']
        for condition,board in nodes.items():
            actor=qwen_action_request(board,32768,123)
            self.assertEqual(actor['messages'][0]['content'],action_request(board,'any','any',32768)['input'][0]['content'])
            self.assertIn(actor['messages'][0]['content'],prompt)
            self.assertEqual(set(schema[condition]['properties']['probabilities']['required']),{m.uci() for m in board.legal_moves})
        self.assertNotIn('reasoning effort low',prompt)
        self.assertIn('thinking enabled, temperature 0.6',prompt)
        self.assertNotIn('f4f5',schema['g4f5']['properties']['probabilities']['required'])

    def test_panel_accepts_only_complete_legal_uci_and_uses_unique_seeds(self):
        _,nodes=forecast_request(self.board,42)
        prediction={'nodes':{c:{'probabilities':{m.uci():float(i==0) for i,m in enumerate(b.legal_moves)}} for c,b in nodes.items()}}
        tree,_=assisted_tree(prediction,LOW_MOVE,nodes); conditions=list(nodes)[:3]; requests=[]
        class Client:
            def __init__(self,**kwargs):self.chat=SimpleNamespace(completions=self)
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def create(self,**kwargs):
                requests.append(kwargs); seed=kwargs['seed']
                prompt=kwargs['messages'][0]['content'];fen=prompt.split('FEN: ',1)[1].splitlines()[0]
                move=next(iter(chess.Board(fen).legal_moves)).uci()
                # Four responses per condition: valid, truncated, prose, illegal.
                mode=(seed-101)%4
                answer=move if mode<2 else ('I choose '+move if mode==2 else 'a1a1')
                raw=dict(model='Qwen/Qwen3-8B',choices=[dict(message=dict(content=answer),finish_reason='length' if mode==1 else 'stop')],usage=dict(prompt_tokens=2,completion_tokens=3,total_tokens=5))
                return SimpleNamespace(model_dump=lambda **kw:raw)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'tree.json').write_text(json.dumps(tree))
            (path/'case.json').write_text(json.dumps(dict(fen=self.board.fen(),history=[])))
            args=SimpleNamespace(provider='qwen',base_url='http://127.0.0.1:1234/v1',run_dir=str(path/'run'),
                forecast=str(path/'tree.json'),case_file=str(path/'case.json'),conditions=conditions,
                sample_actions=4,concurrency=4,model='Qwen/Qwen3-8B',effort=None,max_output_tokens=32768,opponent_limit=4,seed=100)
            with patch('one_shot_tree.AsyncOpenAI',Client),contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(sample_action_panel(args))
            result=json.loads((path/'run'/'panel_summary.json').read_text())
            self.assertEqual(len(requests),12);self.assertEqual(len({r['seed'] for r in requests}),12)
            self.assertEqual(result['errors'],[])
            self.assertTrue(all(b['valid_samples']==1 and b['failed_samples']==3 for b in result['branches']))
            self.assertEqual(result['usage']['total_tokens'],60)
            for r in requests:
                self.assertNotIn('probabilities',r['messages'][0]['content'])
                self.assertEqual(len(r['messages']),1)


if __name__=='__main__':unittest.main()
