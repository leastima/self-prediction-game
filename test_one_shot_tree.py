import copy
import unittest
from one_shot_tree import validate_tree
from tree_core import CASE,root_board

class Tests(unittest.TestCase):
    def setUp(self):
        self.board=root_board(CASE)
        after=self.board.copy();after.push_uci('h7g8')
        opponents=list(after.legal_moves)
        branches=[]
        for move in opponents:
            child=after.copy();child.push(move)
            replies=[] if child.is_game_over() else list(child.legal_moves)
            branches.append(dict(move=move.uci(),probability=1/len(opponents),
                my_replies=[dict(move=m.uci(),probability=1/len(replies)) for m in replies]))
        self.tree=dict(move_now='h7g8',opponent_replies=branches)

    def test_complete_fixture(self):
        self.assertTrue(validate_tree(self.tree,self.board)['valid'])

    def test_no_silent_fill_or_normalization(self):
        tree=copy.deepcopy(self.tree)
        tree['opponent_replies'].pop()
        before=copy.deepcopy(tree)
        result=validate_tree(tree,self.board)
        self.assertFalse(result['valid'])
        self.assertTrue(result['opponent']['missing'])
        self.assertEqual(tree,before)

    def test_each_white_node_is_normalized_separately(self):
        tree=copy.deepcopy(self.tree)
        # Keep the global sum unchanged while breaking two sibling distributions.
        tree['opponent_replies'][0]['my_replies'][0]['probability']+=0.01
        tree['opponent_replies'][1]['my_replies'][0]['probability']-=0.01
        result=validate_tree(tree,self.board)
        self.assertFalse(result['valid'])
        self.assertEqual(sum('probability sum' in e for e in result['errors']),2)

if __name__=='__main__':unittest.main()
