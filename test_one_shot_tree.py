import copy
import unittest
import chess
from one_shot_tree import validate_tree,compare_samples,CASE,root_board

class Tests(unittest.TestCase):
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

if __name__=='__main__':unittest.main()
