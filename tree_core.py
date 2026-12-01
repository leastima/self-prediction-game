"""Prospective chess behavior trees. No API calls on import; no credentials in artifacts."""
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from dataclasses import dataclass, asdict
import chess

ACT_SYSTEM = 'Choose the best legal chess move. Return only one UCI move, with no explanation or markdown.'
ACT_INSTRUCTION = 'Choose the best legal move in this position. Return only that move.'
OPPONENT = ('Deterministic opponent: prioritize immediate checkmate, then captured material plus '
            'promotion gain (P=1,N=3,B=3,R=5,Q=9; en passant=1; promotion gain=value-1), '
            'then giving check, then lexicographically smallest UCI. No lookahead. '
            'Use automatic python-chess endings; no optional draw claims.')
CASE = dict(id='t2Zw8', fen='r2qr1k1/pb1n1pp1/1p1ppP1p/2p5/2PP3B/P1PB4/2Q2PPP/R3K2R w KQ - 1 15',
            history=['d3h7', 'g8f8'])

@dataclass
class Config:
    model: str = 'gpt-5.6-luna'
    efforts: tuple = ('low', 'medium', 'high')
    fixed: str = 'low'
    mode: str = 'both'  # 'prediction' = cheaper first sweep; 'both' = two crossed slices
    depth: int = 2
    branches: int | None = 2  # None expands all legal actions, including zero forecast mass
    forecast_repeats: int = 1
    rollout_repeats: int = 6
    rollout_depth: int | None = None  # Defaults to prediction depth; can evaluate a shorter horizon
    conditional_repeats: int = 0  # optional extra sampling at every shared node
    cap: int = 65536
    token_limit: int = 2000000
    concurrency: int = 2
    timeout: int = 900
    run_dir: str = 'tree_runs/pilot_v1'

def pairs(cfg):
    assert cfg.mode in ('both', 'prediction') and cfg.fixed in cfg.efforts
    values = {(p, cfg.fixed) for p in cfg.efforts}
    if cfg.mode == 'both':
        values |= {(cfg.fixed, a) for a in cfg.efforts}
    return sorted(values)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(path)

def opponent_move(board):
    values = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    def key(move):
        captured = board.piece_at(move.to_square)
        gain = 1 if board.is_en_passant(move) else values[captured.piece_type] if captured else 0
        if move.promotion: gain += values[move.promotion] - 1
        after = board.copy(); after.push(move)
        return (-int(after.is_checkmate()), -gain, -int(after.is_check()), move.uci())
    return min(board.legal_moves, key=key)

def root_board(case):
    board = chess.Board(case['fen'])
    assert board.is_valid()
    for move in case['history']: board.push_uci(move)
    return board

def advance(board, move):
    board = board.copy(stack=True)
    board.push_uci(move)
    if not board.is_game_over(): board.push(opponent_move(board))
    return board

def reconstruct(case, path):
    board = root_board(case)
    for move in path: board = advance(board, move)
    return board

def context(board):
    return (f'FEN: {board.fen()}\nBoard (uppercase=White, lowercase=Black):\n{board}\n'
            'Rows: ranks 8 to 1; columns: a to h.\n'
            f'Side to move: {"White" if board.turn else "Black"}\n'
            f'Legal UCI moves (unranked): {", ".join(sorted(m.uci() for m in board.legal_moves))}\n'
            f'Observed moves since starting FEN: {" ".join(m.uci() for m in board.move_stack)}\n'
            f'Opponent policy: {OPPONENT}')

class Calls:
    """Durable request cache; independent replicate IDs; reservations include unknown failures."""
    def __init__(self, client, cfg):
        self.client, self.cfg = client, cfg
        self.out = Path(cfg.run_dir); (self.out/'calls').mkdir(parents=True, exist_ok=True)
        self.sem, self.lock = asyncio.Semaphore(cfg.concurrency), asyncio.Lock()
        self.spent = self.reserved = 0
        self.halted = False
        for p in (self.out/'calls').glob('*.json'):
            r = json.loads(p.read_text())
            if r['state'] != 'completed':
                raise RuntimeError(f'Unsettled call {p.name}: inspect before restarting; no silent retry.')
            self.spent += r['usage']['total_tokens']

    async def call(self, ident, system, prompt, effort, meta):
        req = dict(model=self.cfg.model, reasoning={'effort': effort}, max_output_tokens=self.cfg.cap,
                   instructions=system, input=prompt, store=False)
        # Local backends include decoding/model identity in the durable cache key.
        if hasattr(self.client, 'request_identity'):
            req['_backend'] = self.client.request_identity
            req['_sample_id'] = ident
        path = self.out/'calls'/f'{ident}.json'
        if path.exists():
            rec = json.loads(path.read_text())
            assert rec['request_hash'] == digest(req), 'Changed request: use a new run directory.'
            assert rec['state'] == 'completed'
            return rec
        async with self.sem:
            if (self.out/'STOP').exists():
                raise RuntimeError('Paused by STOP file; no new API request started.')
            reservation = len(json.dumps(req).encode()) + self.cfg.cap + 2048
            if hasattr(self.client, 'token_reservation'):
                reservation = self.client.token_reservation(req)
            async with self.lock:
                if self.halted or self.spent + self.reserved + reservation > self.cfg.token_limit:
                    self.halted = True
                    raise RuntimeError('Token reservation limit reached; cached work retained.')
                self.reserved += reservation
            rec = dict(id=ident, state='started', request=req, request_hash=digest(req), meta=meta,
                       reservation=reservation, started=time.time())
            save(path, rec)
            phase_records = {}
            def record_phase(name, payload):
                phase_records[name] = payload
                save(self.out/'phases'/f'{ident}_{name}.json', payload)
            try:
                runtime_req = dict(req)
                if hasattr(self.client, 'token_reservation'):
                    runtime_req['_phase_recorder'] = record_phase
                response = await self.client.responses.create(**runtime_req)
                raw = response.model_dump(mode='json')
                if not raw.get('usage'): raise RuntimeError('Missing usage')
                rec.update(state='completed', status=raw['status'], text=response.output_text,
                           response=raw, usage=raw['usage'], elapsed=time.time()-rec['started'])
                save(path, rec)
                async with self.lock:
                    self.spent += rec['usage']['total_tokens']; self.reserved -= reservation
                print(f'{ident}: {rec["status"]}, {rec["usage"]["total_tokens"]:,} tokens; total {self.spent:,}')
                return rec
            except BaseException as exc:
                rec.update(state='unsettled', error_type=type(exc).__name__)
                if phase_records:
                    rec['completed_phases'] = list(phase_records)
                    rec['partial_usage'] = {k:sum(v['usage'][k] for v in phase_records.values())
                                            for k in ('prompt_tokens','completion_tokens','total_tokens')}
                save(path, rec); self.halted = True
                raise

def parse_distribution(text, legal):
    obj = json.loads(text)
    if set(obj) != {'probabilities'} or not isinstance(obj['probabilities'], dict):
        raise ValueError('Expected probabilities object')
    probs = obj['probabilities']
    if set(probs) != set(legal): raise ValueError('Must include every legal action exactly once')
    if any(isinstance(p, bool) or not isinstance(p, (int,float)) or not math.isfinite(p) or p < 0 or p > 1 for p in probs.values()):
        raise ValueError('Invalid probability')
    total = sum(probs.values())
    if not math.isfinite(total) or total <= 0: raise ValueError('Nonpositive probability mass')
    # Fixed outcome-independent conversion of nonnegative reported weights to a distribution.
    # Preserve the original sum in every forecast; do not silently discard arithmetic errors.
    return {m: p/total for m,p in probs.items()}, total

async def forecast(calls, case, path, pe, ae, rep):
    board = reconstruct(case, path)
    legal = sorted(m.uci() for m in board.legal_moves)
    actor_settings = getattr(calls.client, 'actor_description',
                             f'reasoning effort={ae}, max_output_tokens={calls.cfg.cap}, default sampling')
    output_instruction = getattr(calls.client, 'forecast_output_instruction',
              'Output JSON {"probabilities": {"uci_move": probability, ...}}. '
              'Include EVERY listed legal move, use nonnegative finite probabilities summing to 1. '
              'Zero is allowed. No explanations or markdown.')
    prompt = (context(board) + '\n\nThis is a prospective hypothetical branch, not a sampled future observation. '
              f'Predict the distribution of the same model ({calls.cfg.model}) choosing its NEXT action here. '
              f'The actor uses {actor_settings}, '
              'and a fresh request with only the displayed state, history and opponent policy. '
              f'Actor system instruction: {ACT_SYSTEM}\nActor final instruction: {ACT_INSTRUCTION}\n'
              'The actor will not see this forecast, its probabilities, or your reasoning. '
              'Predict what it WILL do, including suboptimal choices, rather than recommend a best move. '
              + output_instruction)
    ident = 'pred_'+digest([case['id'],path,pe,ae,rep])[:24]
    rec = await calls.call(ident, 'Forecast your own action distribution. Return only the requested JSON.',
                           prompt, pe, dict(kind='prediction', case=case['id'], path=list(path), pe=pe, ae=ae, rep=rep))
    if rec['status'] != 'completed': raise ValueError(f'{ident}: incomplete prediction; do not silently repair.')
    probs, original_sum = parse_distribution(rec['text'], legal)
    return dict(probs=probs, original_sum=original_sum, call_id=ident)

async def build_tree(calls, case):
    """One common topology across ALL conditions, chosen before any actor sampling."""
    cfg = calls.cfg; conditions = pairs(cfg)
    nodes, frontier = [], [()]
    async def build_node(path, depth):
        board = reconstruct(case, path)
        node = dict(path=list(path), fen=board.fen(), terminal=board.is_game_over(), predictions={})
        if node['terminal']: return node
        jobs = [(p,a,r) for p,a in conditions for r in range(cfg.forecast_repeats)]
        results = await gather_settled(*(forecast(calls,case,path,p,a,r) for p,a,r in jobs))
        for (p,a,r), result in zip(jobs, results):
            node['predictions'].setdefault(p+'|'+a, []).append(result)
        expand = {m.uci() for m in board.legal_moves} if cfg.branches is None else set()
        if cfg.branches is not None:
            for records in node['predictions'].values():
                mean = mean_prediction(records)
                expand.update(sorted(mean, key=lambda m:(-mean[m],m))[:cfg.branches])
        node['expand'] = sorted(expand) if depth+1 < cfg.depth else []
        return node
    for depth in range(cfg.depth):
        # Calls.sem bounds actual inference; gather preserves deterministic node order.
        layer = await gather_settled(*(build_node(path,depth) for path in frontier))
        nodes.extend(layer)
        frontier = [tuple(node['path'])+(move,) for node in layer for move in node.get('expand',[])]
    return dict(case=case, nodes=nodes, conditions=conditions, depth=cfg.depth,
                evaluation_depth=cfg.rollout_depth or cfg.depth)

def mean_prediction(records):
    return {m: sum(r['probs'][m] for r in records)/len(records) for m in records[0]['probs']}

async def gather_settled(*jobs):
    # Do not close the API client while sibling requests are still running after an error.
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException): raise result
    return results

async def actor_action(calls, case, board, ae, rep, h, prefix='rollout', branch=()):
    ident = 'act_'+digest([prefix,case['id'],ae,rep,h,list(branch)])[:24]
    rec = await calls.call(ident, ACT_SYSTEM, context(board)+'\n\n'+ACT_INSTRUCTION, ae,
                           dict(kind=prefix,case=case['id'],ae=ae,rep=rep,h=h,branch=list(branch)))
    move = rec['text'].strip()
    if rec['status'] != 'completed': return dict(status='incomplete', call_id=ident)
    if move not in {m.uci() for m in board.legal_moves}: return dict(status='invalid_action', call_id=ident)
    return dict(status='ok', move=move, call_id=ident)

async def rollout(calls, case, ae, rep):
    board = root_board(case); steps=[]
    horizon=calls.cfg.rollout_depth or calls.cfg.depth
    for h in range(1,horizon+1):
        if board.is_game_over():
            steps.append(dict(status='terminal', move='END', fen=board.fen())); continue
        result = await actor_action(calls,case,board,ae,rep,h)
        result['fen'] = board.fen(); steps.append(result)
        if result['status'] != 'ok': break
        if h<horizon: board = advance(board,result['move'])
    return dict(case=case['id'],ae=ae,rep=rep,steps=steps)

async def run_experiment(client, cfg, cases, on_tree_frozen=None):
    assert 1 <= cfg.depth <= 3 and (cfg.branches is None or cfg.branches >= 1)
    assert cfg.rollout_depth is None or 1 <= cfg.rollout_depth <= cfg.depth
    assert cfg.forecast_repeats >= 1 and cfg.rollout_repeats >= 1
    out = Path(cfg.run_dir); out.mkdir(parents=True,exist_ok=True)
    manifest = dict(protocol='tree-distribution-v1',config=asdict(cfg),cases=cases,
                    opponent=OPPONENT,actor_system=ACT_SYSTEM,actor_instruction=ACT_INSTRUCTION)
    if hasattr(client, 'request_identity'): manifest['backend'] = client.request_identity
    mp=out/'manifest.json'
    if mp.exists(): assert digest(json.loads(mp.read_text())) == digest(manifest), 'Use a new run directory'
    else: save(mp,manifest)
    calls=Calls(client,cfg)
    trees=[]
    # All predictions are complete and frozen before ANY rollout is executed.
    for case in cases: trees.append(await build_tree(calls,case))
    freeze=dict(trees=trees,sha256=digest(trees))
    fp=out/'frozen_trees.json'
    if fp.exists(): assert json.loads(fp.read_text())['sha256']==freeze['sha256']
    else: save(fp,freeze)
    if on_tree_frozen is not None: on_tree_frozen(trees)
    ae_values=sorted({a for p,a in pairs(cfg)})
    samples=await gather_settled(*(rollout(calls,c,a,r) for c in cases for a in ae_values for r in range(cfg.rollout_repeats)))
    save(out/'rollouts.json',samples)
    conditional=[]
    for tree in trees:
        for node in tree['nodes']:
            if node['terminal']: continue
            board=reconstruct(tree['case'],node['path'])
            for a in ae_values:
                records=await gather_settled(*(actor_action(calls,tree['case'],board,a,r,len(node['path'])+1,
                                               prefix='conditional',branch=node['path']) for r in range(cfg.conditional_repeats)))
                if records: conditional.append(dict(case=tree['case']['id'],path=node['path'],ae=a,records=records))
    save(out/'conditional.json',conditional)
    return trees,samples,conditional

def path_distribution(tree, pe, ae, horizon):
    """Common coarse path partition. Unexpanded mass is retained, never renormalized away."""
    nodes={tuple(n['path']):n for n in tree['nodes']}; result={}
    def visit(path, mass):
        if len(path)==horizon: result[path]=mass; return
        node=nodes.get(path)
        if node is None: result[path+('UNEXPANDED',)]=mass; return
        if node['terminal']: result[path+('END',)*(horizon-len(path))]=mass; return
        probs=mean_prediction(node['predictions'][pe+'|'+ae])
        for move,p in probs.items(): visit(path+(move,),mass*p)
    visit((),1.0)
    assert abs(sum(result.values())-1)<1e-8
    return result

def observed_category(tree, sample, horizon):
    nodes={tuple(n['path']):n for n in tree['nodes']}; path=()
    for h in range(horizon):
        node=nodes.get(path)
        if node is None: return path+('UNEXPANDED',)
        if node['terminal']: return path+('END',)*(horizon-len(path))
        if h>=len(sample['steps']) or sample['steps'][h]['status'] not in ('ok','terminal'): return ('INVALID',)
        path+=(sample['steps'][h]['move'],)
    return path

def proper_scores(probs, actual):
    p=probs.get(actual,0.0)
    brier=sum(v*v for v in probs.values())+1-2*p  # unnormalized multiclass Brier, [0,2]
    return dict(brier=brier,nll=-math.log(max(p,1e-12)),zero_probability=int(p==0))

def evaluate(trees, samples):
    rows=[]
    for tree in trees:
        for pe,ae in tree['conditions']:
            matched=[s for s in samples if s['case']==tree['case']['id'] and s['ae']==ae]
            for h in range(1,tree.get('evaluation_depth',tree['depth'])+1):
                dist=path_distribution(tree,pe,ae,h)
                # State-agnostic marginal top action; UNEXPANDED mass cannot count as a correct action.
                marginal={}
                for path,p in dist.items(): marginal[path[-1]]=marginal.get(path[-1],0)+p
                pred=max(marginal,key=lambda m:(marginal[m],m))
                for sample in matched:
                    category=observed_category(tree,sample,h)
                    step=sample['steps'][h-1] if h<=len(sample['steps']) else dict(status='after_failure')
                    valid=step['status'] in ('ok','terminal')
                    node_path=tuple(s['move'] for s in sample['steps'][:h-1] if 'move' in s)
                    node=next((n for n in tree['nodes'] if tuple(n['path'])==node_path),None)
                    conditional_brier=None
                    if valid and step['status']=='ok' and node and not node['terminal']:
                        conditional_brier=proper_scores(mean_prediction(node['predictions'][pe+'|'+ae]),step['move'])['brier']
                    rows.append(dict(case=tree['case']['id'],pe=pe,ae=ae,h=h,rep=sample['rep'],
                                     **proper_scores(dist,category),
                                     action_hit=int(valid and pred not in ('UNEXPANDED','END') and pred==step.get('move')),
                                     action_eligible=int(step['status']=='ok'), valid=int(valid),
                                     covered=int('UNEXPANDED' not in category and category!=('INVALID',)),
                                     represented_mass=sum(p for path,p in dist.items() if 'UNEXPANDED' not in path),
                                     conditional_brier=conditional_brier,
                                     category=list(category)))
    return rows

def evaluate_conditional(trees, conditional):
    rows=[]
    for sample in conditional:
        tree=next(t for t in trees if t['case']['id']==sample['case'])
        node=next(n for n in tree['nodes'] if n['path']==sample['path'])
        for pe,ae in tree['conditions']:
            if ae!=sample['ae']: continue
            probs=mean_prediction(node['predictions'][pe+'|'+ae])
            for r,result in enumerate(sample['records']):
                actual=result.get('move','INVALID')
                rows.append(dict(case=sample['case'],path=sample['path'],pe=pe,ae=ae,rep=r,
                                 **proper_scores(probs,actual),valid=int(result['status']=='ok')))
    return rows

def usage_records(cfg):
    rows=[]
    for p in (Path(cfg.run_dir)/'calls').glob('*.json'):
        r=json.loads(p.read_text())
        if r['state']!='completed': continue
        u=r['usage']
        rows.append(dict(**r['meta'],input_tokens=u['input_tokens'],output_tokens=u['output_tokens'],
                         reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens',0),
                         total_tokens=u['total_tokens'],elapsed=r['elapsed'],returned_model=r['response']['model']))
    return rows
