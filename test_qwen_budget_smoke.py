import unittest
from qwen_budget_smoke import token_audit


class BudgetAuditTests(unittest.TestCase):
    def test_counts_actual_generated_ids_before_reasoning_end(self):
        r=token_audit([11,12,13,99,21,22],98,99,3)
        self.assertEqual(r['reasoning_tokens_before_end'],3)
        self.assertEqual(r['tokens_after_reasoning_end'],2)
        self.assertTrue(r['budget_verified']);self.assertTrue(r['budget_boundary_reached'])

    def test_missing_boundary_and_over_budget_are_not_successes(self):
        self.assertFalse(token_audit([11,12],98,99,1)['budget_verified'])
        self.assertFalse(token_audit([11,12,99,21],98,99,1)['budget_verified'])
        self.assertFalse(token_audit(None,98,99,3)['budget_verified'])

    def test_natural_early_end_and_generated_start(self):
        r=token_audit([98,11,99,21],98,99,512)
        self.assertEqual(r['reasoning_tokens_before_end'],1)
        self.assertTrue(r['budget_verified']);self.assertFalse(r['budget_boundary_reached'])


if __name__=='__main__':unittest.main()
