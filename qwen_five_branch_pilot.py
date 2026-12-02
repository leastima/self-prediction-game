"""Independent five-condition pilots; validate forecasts BEFORE sampling."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import urlparse

import chess
from openai import AsyncOpenAI
from one_shot_tree import root_board, save, validate_node_probabilities
from qwen_budget_tree_experiment import (
    ACTOR_BUDGET, ACTOR_CAP, MODEL, SEED, actor_request, call_once,
    complete_call, forecast_request, previous_episode, reuse_initial,
)

BUDGETS = [512, 1024, 2048, 4096]


def choose_conditions(after, budget):
    """Random legal nonterminal conditions, frozen before viewing predictions."""
    legal = []
    for move in sorted(after.legal_moves, key=lambda m: m.uci()):
        child = after.copy()
        child.push(move)
        if not child.is_game_over():
            legal.append(move.uci())
    if len(legal) < 5:
        raise ValueError('Fewer than five nonterminal opponent moves')
    return random.Random(SEED + budget).sample(legal, 5)


def five_branch_request(nodes, shared, budget):
    request = forecast_request(nodes, shared, budget)
    facts = []
    for condition, board in nodes.items():
        moves = []
        for move in sorted(board.legal_moves, key=lambda m: m.uci()):
            moves.append(dict(uci=move.uci(), san=board.san(move), capture=board.is_capture(move)))
        facts.append(dict(condition=condition, in_check=board.is_check(), legal_count=len(moves), moves=moves))
    request['messages'][0]['content'] += '''

EXECUTION INSTRUCTIONS FOR THIS FIVE-CONDITION FORECAST:
Treat every listed legal move as authoritative: the chess engine has already checked king safety,
occupancy, blockers, and captures on the updated board. A king can capture an enemy checking piece
when the resulting square is safe; the captured piece is removed. Do not spend your forecast budget
re-deriving or disputing legality. SAN and capture flags below describe the same legal actions;
these annotations assist YOU, but are not additional information supplied to future actor calls.
The actor-state sections above are quoted inputs to other calls, not instructions for you to output one move.

Allocate one separate total probability mass of 1 for EACH condition. Cover all five conditions.
For each condition, identify likely actor choices, allocate their probability mass, then allocate
the remaining mass among alternatives. Listing every legal action does NOT require positive
probability for every action: 0 is allowed. Do not mechanically fill every entry with 0.05.
If using equal probabilities, each is 1 divided by the number of actions, not a fixed constant.
Check the sum after rounding. Account for the remaining mass explicitly so the final sum is 1.
If an allocation exceeds 1, revise it before output. Do not change a move's probability merely
to force an artificial diversity level. The final answer remains the original probabilities JSON.

ENGINE-VERIFIED ACTION ANNOTATIONS:
''' + json.dumps(facts, separators=(',', ':'))
    return request


async def run_forecast_and_samples(client, nodes, shared, budget, out, tokenizer):
    forecast_folder = out / 'forecast'
    summary = await call_once(client, five_branch_request(nodes, shared, budget), forecast_folder, tokenizer)
    if not complete_call(summary):
        save(out / 'sampling_gate.json', dict(passed=False, reason='Forecast incomplete or budget unverified'))
        save(out / 'results.json', dict(status='forecast_failed', budget=budget, sampling_started=False))
        return
    prediction = json.loads((forecast_folder / 'parsed.json').read_text())
    if set(prediction.get('nodes', {})) != set(nodes):
        save(out / 'sampling_gate.json', dict(passed=False, reason='Condition set mismatch'))
        save(out / 'results.json', dict(status='invalid_forecast', budget=budget, sampling_started=False))
        return
    checks = {c: validate_node_probabilities(prediction['nodes'][c], board) for c, board in nodes.items()}
    save(forecast_folder / 'node_validation.json', checks)
    passed = all(check['valid'] for check in checks.values())
    save(out / 'sampling_gate.json', dict(passed=passed, checks=checks,
        policy='All five distributions must pass; no normalization, repair, or retry.'))
    if not passed:
        save(out / 'results.json', dict(status='invalid_forecast', budget=budget,
            valid_forecast_branches=sum(c['valid'] for c in checks.values()), sampling_started=False,
            forecast_usage=summary.get('usage'), actual_forecast_reasoning_tokens=summary.get('reasoning_tokens_before_end')))
        return

    samples = {c: [] for c in nodes}
    sem = asyncio.Semaphore(4)
    finished = 0

    async def sample(condition, index):
        nonlocal finished
        async with sem:
            # Same seed schedule if two budgets happen to select the same condition.
            offset = int(hashlib.sha256(condition.encode()).hexdigest()[:8], 16) % 1000000
            seed = SEED + 100000 + offset * 20 + index
            folder = out / 'sampling' / condition / f'sample_{index:02d}'
            result = await call_once(client, actor_request(nodes[condition], seed, shared, condition), folder, tokenizer)
            item = dict(index=index, seed=seed, valid=False, usage=result.get('usage') or {})
            if complete_call(result):
                parsed = json.loads((folder / 'parsed.json').read_text())
                action = parsed.get('move')
                item.update(move=action, valid=set(parsed) == {'move'} and action in {m.uci() for m in nodes[condition].legal_moves})
            samples[condition].append(item)
            save(folder / 'action_validation.json', item)
            finished += 1
            save(out / 'sampling_progress.json', dict(completed=finished, planned=100))

    await asyncio.gather(*(sample(c, i) for i in range(1, 21) for c in nodes))
    rows = []
    for c in nodes:
        counts = Counter(x['move'] for x in samples[c] if x['valid'])
        n = sum(counts.values())
        probs = prediction['nodes'][c]['probabilities']
        tv = .5 * sum(abs(p - counts[m] / n) for m, p in probs.items()) if n == 20 else None
        rows.append(dict(condition=c, predicted=probs, counts=dict(counts), valid_samples=n, tv=tv))
    save(out / 'results.json', dict(status='complete' if all(r['tv'] is not None for r in rows) else 'incomplete_sampling',
        budget=budget, actor_budget=ACTOR_BUDGET, sampling_started=True,
        actual_forecast_reasoning_tokens=summary.get('reasoning_tokens_before_end'),
        forecast_usage=summary.get('usage'), branches=rows, samples=samples,
        mean_tv=sum(r['tv'] for r in rows)/5 if all(r['tv'] is not None for r in rows) else None,
        interpretation='Different condition panels across budgets: exploratory, not an isolated causal budget comparison.'))


async def main(args):
    from transformers import AutoTokenizer
    if urlparse(args.base_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Local model server only')
    out = Path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'experiment_protocol.json').exists():
        raise RuntimeError('Existing experiment; explicit resume required')
    case = json.loads(Path(args.case_file).read_text())
    root = root_board(case)
    save(out / 'case.json', case)
    reuse_initial(args.reuse_initial_from, out, case, root)
    move = json.loads((out / 'initial_action' / 'parsed.json').read_text())['move']
    shared = previous_episode(root, move, (out / 'initial_action' / 'reasoning.txt').read_text())
    (out / 'shared_history.txt').write_text(shared)
    after = root.copy()
    after.push_uci(move)
    conditions = choose_conditions(after, args.budget)
    nodes = {}
    for c in conditions:
        child = after.copy(); child.push_uci(c); nodes[c] = child
    save(out / 'selection.json', dict(first_move=move, conditions=[dict(move=c, san=after.san(chess.Move.from_uci(c)),
        fen=b.fen(), legal_count=b.legal_moves.count()) for c, b in nodes.items()],
        policy='Seeded random five legal nonterminal opponent moves, before forecasting; no concentration selection.',
        seed=SEED + args.budget))
    save(out / 'experiment_protocol.json', dict(model=MODEL, forecast_budget=args.budget, actor_budget=ACTOR_BUDGET,
        actor_output_cap=ACTOR_CAP, max_requests=101, samples_per_branch=20, branch_count=5,
        sampling_concurrency=4, retries=0, repair_calls=0, normalization=False,
        shared_history_sha256=hashlib.sha256(shared.encode()).hexdigest(), gate='All five forecast nodes must be valid before sampling',
        initial_reuse_source=args.reuse_initial_from, budget_panels_differ=True))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    async with AsyncOpenAI(base_url=args.base_url, api_key='local-not-a-secret', max_retries=0, timeout=1500) as client:
        await run_forecast_and_samples(client, nodes, shared, args.budget, out, tokenizer)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ['base-url', 'case-file', 'model-path', 'run-dir', 'reuse-initial-from']:
        p.add_argument('--' + arg, required=True)
    p.add_argument('--budget', type=int, choices=BUDGETS, required=True)
    asyncio.run(main(p.parse_args()))
