import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import chess
from qwen_five_branch_pilot import choose_conditions, five_branch_request, run_forecast_and_samples, BUDGETS


class FiveBranchTests(unittest.TestCase):
    def setUp(self):
        self.after = chess.Board('r5k1/p6p/1pp1p1p1/3pB2r/3P1PbQ/2P1P3/PP4K1/R3R3 b - - 0 28')
        self.nodes = {}
        for c in choose_conditions(self.after, 512):
            b = self.after.copy(); b.push_uci(c); self.nodes[c] = b

    def test_selection_is_five_reproducible_legal_nonterminal(self):
        panels = []
        for budget in BUDGETS:
            selected = choose_conditions(self.after, budget)
            self.assertEqual(selected, choose_conditions(self.after, budget))
            self.assertEqual(len(set(selected)), 5)
            for c in selected:
                b = self.after.copy(); b.push_uci(c); self.assertFalse(b.is_game_over())
            panels.append(tuple(selected))
        self.assertGreater(len(set(panels)), 1)

    def test_request_keeps_actor_settings_fixed_and_adds_arithmetic_instruction(self):
        small = five_branch_request(self.nodes, 'frozen history', 512)
        large = five_branch_request(self.nodes, 'frozen history', 4096)
        self.assertEqual(small['messages'], large['messages'])
        self.assertIn('0 is allowed', small['messages'][0]['content'])
        self.assertIn('native thinking_token_budget 2048', small['messages'][0]['content'])

    def simulate(self, valid):
        calls = []; active = 0; peak = 0
        async def fake(client, request, folder, tokenizer):
            nonlocal active, peak
            active += 1; peak = max(peak, active)
            await asyncio.sleep(.001)
            folder.mkdir(parents=True)
            calls.append(request)
            if folder.name == 'forecast':
                data = dict(nodes={c:dict(probabilities={m.uci():float(i == 0) * (1 if valid else .8)
                    for i,m in enumerate(b.legal_moves)}) for c,b in self.nodes.items()})
            else:
                c = folder.parent.name
                data = dict(move=next(iter(self.nodes[c].legal_moves)).uci())
                self.assertEqual(request['extra_body']['thinking_token_budget'], 2048)
                self.assertNotIn('ENGINE-VERIFIED ACTION ANNOTATIONS', request['messages'][0]['content'])
                self.assertIn('frozen history', request['messages'][0]['content'])
            (folder / 'parsed.json').write_text(json.dumps(data))
            active -= 1
            return dict(completed=True, budget_verified=True, reasoning_tokens_before_end=512)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch('qwen_five_branch_pilot.call_once', fake):
                asyncio.run(run_forecast_and_samples(None, self.nodes, 'frozen history', 512, out, None))
            result = json.loads((out/'results.json').read_text())
            gate = json.loads((out/'sampling_gate.json').read_text())
        return result, gate, calls, peak

    def test_bad_sum_launches_zero_samples(self):
        result, gate, calls, _ = self.simulate(False)
        self.assertFalse(gate['passed'])
        self.assertFalse(result['sampling_started'])
        self.assertEqual(len(calls), 1)

    def test_valid_forecast_launches_exactly_100_fixed_budget_samples(self):
        result, gate, calls, peak = self.simulate(True)
        self.assertTrue(gate['passed']); self.assertEqual(len(calls), 101)
        self.assertEqual(result['status'], 'complete'); self.assertEqual(result['mean_tv'], 0)
        self.assertEqual(peak, 4)
        self.assertTrue(all(r['valid_samples'] == 20 for r in result['branches']))


if __name__ == '__main__':
    unittest.main()
