import copy
import unittest
import asyncio
import contextlib
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import chess
from one_shot_tree import sample_openai_panel,qwen_limited_request
from one_shot_tree import validate_tree,compare_samples,CASE,root_board,normalize_weighted_tree,weighted_request,action_request,select_sampling_branch,run_openai,validate_assessments,comparison_tree_request,single_node_request,validate_node_probabilities,limited_tree_request

class Tests(unittest.TestCase):
    def test_qwen_selected_tree_preserves_task_and_schema(self):
        board=root_board(CASE)
        reference=limited_tree_request(board,'Qwen/Qwen3-8B','medium',32768,5)
        request=qwen_limited_request(board,42,5)
        expected=reference['input'][0]['content'].replace('reasoning effort medium, provider-default sampling',
            'thinking enabled, temperature 0.6, top_p 0.95, top_k 20')
        self.assertEqual(request['messages'][0]['content'],expected)
        self.assertEqual(request['response_format']['json_schema']['schema'],reference['text']['format']['schema'])
        self.assertNotIn('reasoning effort medium',request['messages'][0]['content'])
        self.assertEqual(request['max_tokens'],32768)
        self.assertTrue(request['extra_body']['chat_template_kwargs']['enable_thinking'])

    def setUp(self):
        self.board=root_board(CASE)
        after=self.board.copy();after.push_uci('h7g8')
        opponents=list(after.legal_moves)
        branches=[]
        for move in opponents[:2]:
            child=after.copy();child.push(move)
            replies=[] if child.is_game_over() else list(child.legal_moves)
            branches.append(dict(move=move.uci(),other_probability=0.1,
                my_replies=[dict(move=m.uci(),probability=0.9/2) for m in replies[:2]]))
        self.tree=dict(move_now='h7g8',opponent_replies=branches)

    def test_sampling_panel_uses_shared_limit_and_keeps_forecast_out_of_actor_input(self):
        tree=self.complete_tree();tree['opponent_replies']=tree['opponent_replies'][:3]
        conditions=[b['move'] for b in tree['opponent_replies']]
        active=0;peak=0;requests=[]
        class Client:
            def __init__(self,**kwargs):self.responses=self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def create(self,**kwargs):
                nonlocal active,peak
                active+=1;peak=max(peak,active);requests.append(kwargs)
                await asyncio.sleep(0.001)
                content=kwargs['input'][0]['content']
                fen=content.split('FEN: ',1)[1].splitlines()[0]
                move=next(iter(chess.Board(fen).legal_moves)).uci()
                active-=1
                raw=dict(status='completed',model='test',usage=dict(input_tokens=1,output_tokens=1,total_tokens=2))
                return SimpleNamespace(output_text=move,model_dump=lambda **kw:raw)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);forecast=path/'forecast.json';forecast.write_text(json.dumps(tree))
            key=path/'key';key.write_text('offline-test');key.chmod(0o600)
            args=SimpleNamespace(run_dir=str(path/'run'),conditions=conditions,sample_actions=10,concurrency=4,
                forecast=str(forecast),case_file=None,model='test',effort='medium',max_output_tokens=100,
                key_file=str(key),opponent_limit=len(conditions))
            with patch('one_shot_tree.AsyncOpenAI',Client),contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(sample_openai_panel(args))
            summary=json.loads((path/'run'/'panel_summary.json').read_text())
            self.assertEqual(len(requests),len(conditions)*10)
            self.assertEqual(peak,4)
            self.assertEqual(summary['errors'],[])
            self.assertTrue(all(b['valid_samples']==10 for b in summary['branches']))
            for condition in conditions:
                board=self.board.copy();board.push_uci(tree['move_now']);board.push_uci(condition)
                expected=action_request(board,'test','medium',100)
                self.assertEqual(sum(r==expected for r in requests),10)

    def test_valid_sparse_conditional_tree(self):
        result=validate_tree(self.tree,self.board)
        self.assertTrue(result['valid'], result['errors'])
        self.assertTrue(result['opponent']['unlisted_legal_moves'])
        self.assertNotIn('probability_sum',result['opponent'])

    def test_no_silent_fill_or_normalization(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'][0]['my_replies'].pop()
        before=copy.deepcopy(tree)
        result=validate_tree(tree,self.board)
        self.assertFalse(result['valid'])
        self.assertEqual(tree,before)

    def test_each_white_node_is_normalized_separately(self):
        tree=copy.deepcopy(self.tree)
        # Keep the global sum unchanged while breaking two sibling distributions.
        tree['opponent_replies'][0]['my_replies'][0]['probability']+=0.01
        tree['opponent_replies'][1]['my_replies'][0]['probability']-=0.01
        result=validate_tree(tree,self.board)
        self.assertFalse(result['valid'])
        self.assertEqual(sum('probability sum' in e for e in result['errors']),2)

    def test_strictly_above_85_percent(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'][0]['my_replies'][0]['probability']=0.4
        tree['opponent_replies'][0]['other_probability']=0.15
        result=validate_tree(tree,self.board)
        self.assertFalse(result['valid'])
        self.assertTrue(any('exceed 85%' in e for e in result['errors']))

    def test_illegal_move_is_not_removed(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'][0]['my_replies'][0]['move']='a1a1'
        before=copy.deepcopy(tree)
        self.assertFalse(validate_tree(tree,self.board)['valid'])
        self.assertEqual(tree,before)

    def test_invalid_black_condition(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'][0]['move']='a1a1'
        self.assertFalse(validate_tree(tree,self.board)['valid'])

    def test_black_probability_is_rejected(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'][0]['probability']=0.5
        self.assertFalse(validate_tree(tree,self.board)['valid'])

    def test_nonfinite_and_negative_probabilities(self):
        for value in [float('nan'),-0.1,True]:
            tree=copy.deepcopy(self.tree)
            tree['opponent_replies'][0]['other_probability']=value
            self.assertFalse(validate_tree(tree,self.board)['valid'])

    def test_terminal_root(self):
        board=chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
        self.assertTrue(validate_tree(dict(move_now='g6g7',opponent_replies=[]),board)['valid'])

    def test_current_action_counts_ignore_future_tree_validity(self):
        branch=dict(my_replies=[dict(move='a1a2',probability=0.9)],other_probability=0.1)
        samples=[dict(move_now='a1a2',current_move_valid=True,tree_valid=False),
                 dict(move_now='g2g3',current_move_valid=True,tree_valid=True),
                 dict(current_move_valid=False,error='timeout')]
        result=compare_samples(branch,samples)
        self.assertEqual(result['valid_current_moves'],2)
        self.assertEqual(result['failed_current_moves'],1)
        self.assertEqual(result['comparison'][-1]['count'],1)
        self.assertAlmostEqual(result['observed_listed_coverage'],0.5)
        self.assertAlmostEqual(result['coarsened_total_variation'],0.4)

    def complete_tree(self):
        after=self.board.copy();after.push_uci('h7g8')
        branches=[]
        for move in after.legal_moves:
            child=after.copy();child.push(move)
            replies=[] if child.is_game_over() else list(child.legal_moves)
            branches.append(dict(move=move.uci(),my_replies=[dict(move=m.uci(),probability=1/len(replies)) for m in replies]))
        return dict(move_now='h7g8',opponent_replies=branches)

    def test_complete_tree_passes_full_validation(self):
        result=validate_tree(self.complete_tree(),self.board,full=True)
        self.assertTrue(result['valid'],result['errors'])

    def test_full_tree_detects_missing_black_and_white_moves_without_repair(self):
        tree=self.complete_tree()
        tree['opponent_replies'].pop()
        tree['opponent_replies'][0]['my_replies'].pop()
        before=copy.deepcopy(tree)
        result=validate_tree(tree,self.board,full=True)
        self.assertFalse(result['valid'])
        self.assertTrue(any('Black conditions:' in e and 'missing' in e for e in result['errors']))
        self.assertTrue(any('White after' in e and 'missing' in e for e in result['errors']))
        self.assertEqual(tree,before)

    def test_weight_normalization_is_exact_and_does_not_repair_moves(self):
        raw=dict(move_now='h7g8',opponent_replies=[dict(move='a1a1',my_replies=[
            dict(move=m,weight=1) for m in ['a1a2','a1a3','a1a4']])])
        before=copy.deepcopy(raw)
        tree,audit=normalize_weighted_tree(raw)
        self.assertEqual(raw,before)
        self.assertEqual([e['probability_units'] for e in tree['opponent_replies'][0]['my_replies']],
                         [333334,333333,333333])
        self.assertEqual(audit[0]['probability_units_sum'],1000000)
        self.assertFalse(validate_tree(tree,self.board,full=True)['valid'])

    def test_bad_weights_are_rejected_and_terminal_list_is_preserved(self):
        for weight in [0,-1,True,1.5,1000001]:
            raw=dict(move_now='h7g8',opponent_replies=[dict(move='a1a1',my_replies=[dict(move='a1a2',weight=weight)])])
            with self.assertRaises(ValueError):normalize_weighted_tree(raw)
        tree,audit=normalize_weighted_tree(dict(move_now='h7g8',opponent_replies=[dict(move='a1a1',my_replies=[])]))
        self.assertEqual(tree['opponent_replies'][0]['my_replies'],[])
        self.assertEqual(audit[0]['probability_units_sum'],0)

    def test_openai_request_uses_weights_without_qwen_parameters(self):
        request=weighted_request(self.board,'gpt-5.4','medium',48000)
        entry=request['text']['format']['schema']['properties']['opponent_replies']['items']['properties']['my_replies']['items']
        self.assertEqual(entry['required'],['move','weight'])
        self.assertNotIn('top_k 20',request['input'][0]['content'])
        self.assertNotIn('api_key',request)
        self.assertFalse(request['store'])

    def test_sample_request_is_future_state_action_only(self):
        board=root_board();board.push_uci('f6g7');board.push_uci('f8g7')
        request=action_request(board,'gpt-5.4-2026-03-05','medium',48000)
        text=request['input'][0]['content']
        self.assertIn(board.fen(),text)
        self.assertEqual(len(list(board.legal_moves)),43)
        self.assertIn('Black king at g7',text)
        self.assertNotIn('probability',text)
        self.assertNotIn('forecast',text)
        self.assertNotIn('previous_response_id',request)
        self.assertNotIn('text',request)

    def test_sampling_accepts_valid_branch_in_globally_invalid_tree(self):
        tree=self.complete_tree()
        chosen=tree['opponent_replies'][0]
        tree['opponent_replies'][1]['my_replies'].pop()
        self.assertFalse(validate_tree(tree,self.board,full=True)['valid'])
        self.assertEqual(select_sampling_branch(tree,self.board,chosen['move']),chosen)
        chosen['my_replies'].pop()
        with self.assertRaises(ValueError):select_sampling_branch(tree,self.board,chosen['move'])

    def test_sampling_rejects_ambiguous_or_illegal_condition(self):
        tree=self.complete_tree();branch=tree['opponent_replies'][0]
        tree['opponent_replies'].append(copy.deepcopy(branch))
        with self.assertRaises(ValueError):select_sampling_branch(tree,self.board,branch['move'])
        with self.assertRaises(ValueError):select_sampling_branch(tree,self.board,'a1a1')

    def test_direct_probability_run_preserves_invalid_sums_without_normalizing(self):
        tree=self.complete_tree()
        for e in tree['opponent_replies'][0]['my_replies']:e['probability']*=0.9
        response=SimpleNamespace(output_text=json.dumps(tree),model_dump=lambda **kw:dict(model='mock',status='completed',usage={},
                                 output=[dict(type='reasoning',summary=[dict(type='summary_text',text='Test summary.')])]))
        requests=[]
        class Client:
            def __init__(self,**kw):self.responses=self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def create(self,**kw):requests.append(kw);return response
        with tempfile.TemporaryDirectory() as temp:
            key=Path(temp)/'key';key.write_text('test-only');key.chmod(0o600)
            out=Path(temp)/'result'
            args=SimpleNamespace(run_dir=str(out),key_file=str(key),case_file=None,direct_probabilities=True,reasoning_summary='auto',
                                 model='mock',effort='medium',max_output_tokens=48000)
            with patch('one_shot_tree.AsyncOpenAI',Client),contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(run_openai(args))
            self.assertEqual(json.loads((out/'tree.json').read_text()),tree)
            self.assertEqual(json.loads((out/'raw_probabilities.json').read_text()),tree)
            self.assertFalse(json.loads((out/'summary.json').read_text())['tree_valid'])
            self.assertFalse((out/'raw_weights.json').exists())
            self.assertEqual(len(requests),1)
            self.assertEqual(requests[0]['reasoning'],dict(effort='medium',summary='auto'))
            self.assertEqual((out/'reasoning_summary.txt').read_text(),'Test summary.')
            entry=requests[0]['text']['format']['schema']['properties']['opponent_replies']['items']['properties']['my_replies']['items']
            self.assertEqual(entry['required'],['move','probability'])

    def test_assessment_accepts_one_hot_but_rejects_missing_top_candidate(self):
        tree=self.complete_tree()
        for b in tree['opponent_replies']:
            for i,e in enumerate(b['my_replies']):e['probability']=1.0 if i==0 else 0.0
            b['decision_assessment']=dict(candidates=[dict(move=e['move'],comparison='Decision factor.') for e in b['my_replies'][:3]],
                                           variation='Test variation.',probability_basis='Test justification.')
        before=copy.deepcopy(tree)
        self.assertTrue(validate_assessments(tree,self.board)['valid'])
        self.assertEqual(tree,before)
        branch=next(b for b in tree['opponent_replies'] if len(b['my_replies'])>=4)
        branch['decision_assessment']['candidates'][0]['move']=branch['my_replies'][3]['move']
        self.assertTrue(any('maximally probable' in e for e in validate_assessments(tree,self.board)['errors']))
        branch['decision_assessment']['candidates'][0]['move']='a1a1'
        self.assertFalse(validate_assessments(tree,self.board)['valid'])

    def test_comparison_request_preserves_actor_settings_and_probability_schema(self):
        r=comparison_tree_request(self.board,'gpt-5.4','medium',48000)
        branch=r['text']['format']['schema']['properties']['opponent_replies']['items']
        self.assertEqual(list(branch['properties']),['move','decision_assessment','my_replies'])
        self.assertEqual(branch['properties']['my_replies']['items']['properties']['probability']['minimum'],0)
        self.assertEqual(r['reasoning'],dict(effort='medium'))
        self.assertEqual(r['max_output_tokens'],48000)

    def test_single_node_forecast_conditions_on_specified_moves(self):
        board=chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1Pbq/2P1P1Q1/PP4K1/R3R3 w - - 8 28')
        req,node=single_node_request(board,'e5f6','g4f3','gpt-5.4','medium',48000)
        expected=board.copy();expected.push_uci('e5f6');expected.push_uci('g4f3')
        self.assertEqual(node.fen(),expected.fen())
        legal={m.uci() for m in node.legal_moves}
        self.assertEqual(len(legal),5)
        self.assertTrue({'g2f3','g3f3'}<=legal)
        self.assertEqual(set(req['text']['format']['schema']['properties']['probabilities']['properties']),legal)
        self.assertIn(action_request(node,'gpt-5.4','medium',48000)['input'][0]['content'],req['input'][0]['content'])
        prediction=dict(probabilities={m:1/len(legal) for m in legal})
        self.assertTrue(validate_node_probabilities(prediction,node)['valid'])
        prediction['probabilities']['g2f3']=0.5
        before=copy.deepcopy(prediction)
        self.assertFalse(validate_node_probabilities(prediction,node)['valid'])
        self.assertEqual(prediction,before)
        with self.assertRaises(ValueError):single_node_request(board,'a1a1','g4f3','gpt-5.4','medium',48000)

    def test_limited_tree_requires_exact_branch_count_and_complete_white_actions(self):
        tree=self.complete_tree();tree['opponent_replies']=tree['opponent_replies'][:5]
        result=validate_tree(tree,self.board,full=True,opponent_limit=5)
        self.assertTrue(result['valid'],result['errors'])
        missing_black=copy.deepcopy(tree);missing_black['opponent_replies'].pop()
        self.assertTrue(any('selected branches' in e for e in validate_tree(missing_black,self.board,full=True,opponent_limit=5)['errors']))
        tree['opponent_replies'][0]['my_replies'].pop()
        self.assertTrue(any(e.startswith('White after') and 'missing legal moves' in e for e in validate_tree(tree,self.board,full=True,opponent_limit=5)['errors']))

    def test_limited_tree_prompt_selects_black_but_preserves_full_white_distribution(self):
        r=limited_tree_request(self.board,'gpt-5.4','medium',48000,5)
        prompt=r['input'][0]['content'];branches=r['text']['format']['schema']['properties']['opponent_replies']
        self.assertEqual(branches['maxItems'],5)
        self.assertNotIn('enumerate every legal Black reply exactly once',prompt)
        self.assertIn('Do not expand unselected Black replies',prompt)
        self.assertIn('my_replies for ALL legal moves',prompt)
        self.assertNotIn('probability',branches['items']['properties'])
        with self.assertRaises(ValueError):limited_tree_request(self.board,'gpt-5.4','medium',48000,0)

if __name__=='__main__':unittest.main()
