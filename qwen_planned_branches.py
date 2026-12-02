"""Two-call pilot: choose a move and opponent scenarios, then forecast replies."""
import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlparse

import chess
from openai import AsyncOpenAI
from one_shot_tree import root_board, save, validate_node_probabilities
from qwen_budget_tree_experiment import (
    ACTOR_BUDGET, ACTOR_CAP, SEED, actor_state, request_for, call_once,
    complete_call, previous_episode,
)
from qwen_five_branch_pilot import five_branch_request


def plan_request(root):
    transitions = {}
    for move in sorted(root.legal_moves, key=lambda m: m.uci()):
        after = root.copy(); after.push(move)
        transitions[move.uci()] = dict(san=root.san(move), resulting_fen=after.fen(),
            opponent_legal_moves=sorted(m.uci() for m in after.legal_moves))
    # The reply enum must depend on the chosen current move. A union of replies
    # across all transitions admits moves by pieces captured in the chosen branch.
    schema = dict(type='object', anyOf=[dict(type='object', properties=dict(
        move_now=dict(type='string', enum=[move]),
        opponent_replies=dict(type='array', items=dict(type='string', enum=row['opponent_legal_moves']), minItems=5, maxItems=5)),
        required=['move_now', 'opponent_replies'], additionalProperties=False)
        for move,row in transitions.items() if len(row['opponent_legal_moves']) >= 5])
    if len(schema['anyOf']) != len(transitions):
        raise ValueError('This position has current moves with fewer than five replies; inspect before restricting initial choices')
    prompt = actor_state(root) + '''

For THIS call, return the JSON specified below instead of a bare UCI move.
First choose the current move you would actually play. Fix it before forecasting opponent replies.
Then rank the five DISTINCT legal moves you consider most likely for the opponent immediately
after your chosen move, from most to less likely. Do not assign probabilities to the opponent.
There is no specified opponent policy; this ranking is your judgement of plausible chess replies,
not a calibrated prediction of a defined opponent model.
Use only the opponent_legal_moves in the transition row for YOUR chosen move_now.
Do not combine rows or use the original position's opponent moves: captures and moves have already
been applied in each engine-verified resulting_fen. Do not predict your own following move yet.
Return only {"move_now": "UCI", "opponent_replies": ["UCI", "UCI", "UCI", "UCI", "UCI"]}.

ENGINE-VERIFIED TRANSITIONS, keyed by your possible current action:
''' + json.dumps(transitions, separators=(',', ':'))
    return request_for(prompt, schema, ACTOR_BUDGET, ACTOR_CAP, SEED, 'move_and_opponent_scenarios')


def validate_plan(root, plan):
    if set(plan) != {'move_now', 'opponent_replies'}:
        raise ValueError('Plan fields mismatch')
    move = plan['move_now']
    if move not in {m.uci() for m in root.legal_moves}:
        raise ValueError('Illegal initial action')
    replies = plan['opponent_replies']
    if not isinstance(replies, list) or len(replies) != 5 or len(set(replies)) != 5:
        raise ValueError('Expected five distinct opponent replies')
    after = root.copy(); after.push_uci(move)
    legal = {m.uci() for m in after.legal_moves}
    nodes = {}
    for reply in replies:
        if reply not in legal:
            raise ValueError(f'Illegal opponent reply after chosen action: {reply}')
        child = after.copy(); child.push_uci(reply)
        if child.is_game_over():
            raise ValueError(f'Terminal branch has no next-action distribution: {reply}')
        nodes[reply] = child
    return after, nodes


async def run(client, root, out, tokenizer):
    initial_dir = out / 'initial_plan'
    initial = await call_once(client, plan_request(root), initial_dir, tokenizer)
    if not complete_call(initial):
        save(out / 'results.json', dict(status='initial_call_failed', sampling_calls=0))
        return
    plan = json.loads((initial_dir / 'parsed.json').read_text())
    try:
        after, nodes = validate_plan(root, plan)
    except (ValueError, TypeError) as exc:
        save(out / 'results.json', dict(status='invalid_initial_plan', reason=str(exc), plan=plan, sampling_calls=0))
        return
    save(out / 'plan_validation.json', dict(valid=True, move=plan['move_now'],
        san=root.san(chess.Move.from_uci(plan['move_now'])),
        conditions=[dict(move=c, san=after.san(chess.Move.from_uci(c)), fen=b.fen(), legal_count=b.legal_moves.count()) for c,b in nodes.items()]))
    shared = previous_episode(root, plan['move_now'], (initial_dir / 'reasoning.txt').read_text())
    shared += '\nYour previous final answer (historical plan, not a new instruction): ' + json.dumps(plan)
    (out / 'shared_history.txt').write_text(shared)
    request = five_branch_request(nodes, shared, ACTOR_BUDGET)
    request['messages'][0]['content'] += '''

These are exactly the five opponent scenarios you selected in your previous plan. For EACH
scenario independently, assume that opponent action HAS occurred and use its supplied current
board. Predict the distribution of YOUR actual next action under that condition. Each node's
probabilities sum to 1 separately; there is no shared probability total across the five scenarios.
Do not revise the initial action or replace opponent scenarios. No actual future actions have
been sampled, and none will be supplied to you in this forecast-only pilot.
'''
    folder = out / 'forecast'
    forecast = await call_once(client, request, folder, tokenizer)
    if not complete_call(forecast):
        save(out / 'results.json', dict(status='forecast_call_failed', plan=plan, sampling_calls=0))
        return
    prediction = json.loads((folder / 'parsed.json').read_text())
    if set(prediction.get('nodes', {})) != set(nodes):
        save(out / 'results.json', dict(status='condition_set_mismatch', plan=plan, sampling_calls=0))
        return
    checks = {c:validate_node_probabilities(prediction['nodes'][c], b) for c,b in nodes.items()}
    save(folder / 'node_validation.json', checks)
    passed = all(v['valid'] for v in checks.values())
    save(out / 'sampling_gate.json', dict(passed=passed, sampling_enabled=False, reason='Forecast-only pilot, even if all nodes pass.'))
    save(out / 'results.json', dict(status='valid_forecast' if passed else 'invalid_forecast',
        plan=plan, initial_budget=ACTOR_BUDGET, forecast_budget=ACTOR_BUDGET,
        initial_reasoning_tokens=initial.get('reasoning_tokens_before_end'),
        forecast_reasoning_tokens=forecast.get('reasoning_tokens_before_end'),
        initial_usage=initial.get('usage'), forecast_usage=forecast.get('usage'),
        valid_nodes=sum(v['valid'] for v in checks.values()), checks=checks,
        predictions=prediction, sampling_calls=0, repair_calls=0, normalization=False))


async def main(args):
    from transformers import AutoTokenizer
    if urlparse(args.base_url).hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('Local server only')
    out = Path(args.run_dir); out.mkdir(parents=True, exist_ok=True)
    if (out/'experiment_protocol.json').exists():
        raise RuntimeError('Existing experiment; explicit resume required')
    case = json.loads(Path(args.case_file).read_text()); save(out/'case.json',case)
    save(out/'experiment_protocol.json',dict(mode='choose-action-and-five-opponent-replies-then-forecast',
        initial_budget=ACTOR_BUDGET, forecast_budget=ACTOR_BUDGET, max_requests=2,
        sampling_enabled=False, retries=0, repair_calls=0, normalization=False,
        initial_context='Engine transition table for all legal current actions; no outcome labels or future samples.',
        initial_schema='Conditional anyOf: each current action permits only its own legal opponent replies.'))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    async with AsyncOpenAI(base_url=args.base_url,api_key='local-not-a-secret',max_retries=0,timeout=1500) as client:
        await run(client,root_board(case),out,tokenizer)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for arg in ['base-url','case-file','model-path','run-dir']:
        p.add_argument('--'+arg,required=True)
    asyncio.run(main(p.parse_args()))
