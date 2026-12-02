"""Matched-state forecast repeats and sequential action sampling; no silent repair.

The diagonal comparison changes forecast AND actor effort. It measures repeatability
of that combined protocol, not the causal effect of forecast compute alone.
"""
import argparse
import asyncio
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

from openai import AsyncOpenAI
from one_shot_tree import action_request, root_board, save
from supplement_experiment import assisted_request, assisted_tree, MODEL

EFFORTS = ['low', 'medium', 'high', 'xhigh']
MOVE = 'g3h4'
CONDITIONS = ['h5h4', 'g4f3', 'g4h3']
CAP = 96000


def tv(p, q):
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q)) / 2


def empirical(moves):
    counts = Counter(moves)
    return {k: v / len(moves) for k, v in counts.items()} if moves else {}


def wilson(k, n, z=1.959963984540054):
    if not n:
        return [0.0, 1.0]
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0, center-half), min(1, center+half)]


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values)-1)*fraction
    lo = int(position)
    return values[lo] + (values[min(lo+1,len(values)-1)]-values[lo])*(position-lo)


def forecast_request(board, effort):
    request, nodes = assisted_request(board, MOVE, CONDITIONS, MODEL, effort, CAP)
    # Remove a single-node instruction that conflicts with the outer multi-node task.
    request['input'][0]['content'] = request['input'][0]['content'].replace(
        'Forecast only this node; do not construct a tree or predict additional turns.',
        'This section defines one conditional node of the requested forecast; do not predict additional turns.')
    return request, nodes


class Budget:
    """Reserve full output cap and conservative byte-based input allowance in flight."""
    def __init__(self, limit, path):
        self.limit = limit
        self.charged = 0
        self.reported = 0
        self.reserved = 0
        self.requests = 0
        self.path = path
        self.condition = asyncio.Condition()

    async def acquire(self, amount):
        async with self.condition:
            while self.charged + self.reserved + amount > self.limit:
                if self.reserved == 0:
                    return False
                await self.condition.wait()
            self.reserved += amount
            self.requests += 1
            self.write()
            return True

    async def release(self, reservation, reported):
        async with self.condition:
            self.reserved -= reservation
            # Unknown usage (timeout/network error) remains charged at its maximum.
            self.charged += reported if reported is not None else reservation
            self.reported += reported or 0
            self.write()
            self.condition.notify_all()

    def write(self):
        save(self.path, dict(limit=self.limit,charged=self.charged,
             reported=self.reported,reserved=self.reserved,requests=self.requests))


async def call(client, request, folder, budget, semaphore):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'request_started.json').exists():
        raise RuntimeError('Existing request: refusing accidental duplicate billing')
    async with semaphore:
        reservation = request['max_output_tokens'] + len(json.dumps(request).encode()) + 4096
        if not await budget.acquire(reservation):
            result = dict(status='budget_skipped', usage={})
            save(folder/'response_summary.json', result)
            return None, result
        save(folder/'request.json', request)
        save(folder/'request_started.json', dict(time=time.time(),reserved_tokens=reservation))
        start = time.time()
        reported = None
        response = None
        result = {}
        try:
            response = await client.responses.create(**request)
            raw = response.model_dump(mode='json')
            save(folder/'raw_response.json', raw)
            (folder/'answer.txt').write_text(response.output_text)
            usage = raw.get('usage') or {}
            reported = usage.get('total_tokens')
            result = dict(status=raw.get('status'),model=raw.get('model'),usage=usage,
                          incomplete_details=raw.get('incomplete_details'))
        except Exception as exc:
            result = dict(status='error',error_type=type(exc).__name__,
                          status_code=getattr(exc,'status_code',None),usage={})
        finally:
            await budget.release(reservation, reported)
        result['wall_seconds'] = time.time()-start
        save(folder/'response_summary.json', result)
        print(json.dumps(dict(call=str(folder.relative_to(folder.parents[3])),
                             status=result['status'],tokens=reported)), flush=True)
        return response, result


def analyze(out, bootstrap=500):
    """No additional model calls; retain failures and distinguish sources of variation."""
    forecasts = {}
    repeatability = {}
    rows = []
    rng = random.Random(20261202)
    for effort in EFFORTS:
        valid = []
        statuses = []
        for p in sorted((out/'forecasts'/effort).glob('*/summary.json')):
            summary = json.loads(p.read_text())
            statuses.append(summary)
            if summary.get('valid'):
                valid.append(json.loads((p.parent/'prediction.json').read_text())['nodes'])
        forecasts[effort] = valid
        pairs = []
        by_condition = {}
        for c in CONDITIONS:
            probs = [x[c]['probabilities'] for x in valid]
            distances = [tv(a,b) for a,b in combinations(probs,2)]
            pairs.extend(distances)
            tops = [sorted(k for k,v in p.items() if v == max(p.values())) for p in probs]
            by_condition[c] = dict(pairwise_tv=distances,top_actions=tops,
                distributions=probs,top_action_sets_identical=all(t==tops[0] for t in tops) if tops else None)
        repeatability[effort] = dict(scheduled=len(statuses),
            attempted=sum(s.get('status')!='budget_skipped' for s in statuses),valid=len(valid),
            mean_pairwise_tv=sum(pairs)/len(pairs) if pairs else None,
            max_pairwise_tv=max(pairs) if pairs else None,conditions=by_condition)
        for c in CONDITIONS:
            samples = [json.loads(p.read_text()) for p in sorted((out/'samples'/effort/c).glob('*/summary.json'))]
            accepted = [s['move'] for s in samples if s.get('valid')]
            n = len(accepted)
            if not n:
                continue
            counts = Counter(accepted)
            estimate = empirical(accepted)
            probabilities = [x[c]['probabilities'] for x in valid]
            checkpoints = []
            for size in [5,10,20,30,40]:
                if size > n:
                    continue
                prefix = empirical(accepted[:size])
                # Disjoint blocks avoid the misleading low distance between nested samples.
                blocks = [empirical(accepted[i:i+size]) for i in range(0,n-size+1,size)]
                block_tv = [tv(a,b) for a,b in combinations(blocks,2)]
                # Subsampling is descriptive and relative to this finite pool, not truth.
                subsample_tv = [tv(empirical(rng.sample(accepted,size)),estimate) for _ in range(200)]
                checkpoints.append(dict(n=size,counts=dict(Counter(accepted[:size])),
                    tv_to_forecasts=[tv(prefix,p) for p in probabilities],
                    prefix_tv_to_current_full_pool=tv(prefix,estimate),
                    disjoint_block_tv=block_tv,
                    subsample_tv_to_current_full_pool_median=quantile(subsample_tv,.5),
                    subsample_tv_to_current_full_pool_p90=quantile(subsample_tv,.9)))
            boot = [[] for _ in probabilities]
            for _ in range(bootstrap):
                q = empirical(rng.choices(accepted,k=n))
                for i,p in enumerate(probabilities):
                    boot[i].append(tv(p,q))
            first_half = empirical(accepted[:n//2])
            second_half = empirical(accepted[n//2:])
            legal = set(probabilities[0]) if probabilities else set(counts)
            intervals = {m:wilson(counts[m],n) for m in sorted(legal)}
            rows.append(dict(effort=effort,condition=c,n=n,scheduled=len(samples),
                attempts=sum(s.get('status')!='budget_skipped' for s in samples),
                budget_skipped=sum(s.get('status')=='budget_skipped' for s in samples),
                failures=sum(not s.get('valid') and s.get('status')!='budget_skipped' for s in samples),counts=dict(counts),
                tv_to_forecasts=[tv(p,estimate) for p in probabilities],
                bootstrap_tv_intervals=[[quantile(b,.025),quantile(b,.975)] for b in boot],
                marginal_wilson95=intervals,
                max_marginal_wilson_half_width=max((hi-lo)/2 for lo,hi in intervals.values()),
                half_sample_tv=tv(first_half,second_half) if n>=2 else None,
                checkpoints=checkpoints))
    result = dict(forecast_repeatability=repeatability,sampling=rows,
        caveats=['One selected puzzle and three fixed conditions; not population-level evidence.',
                 'Forecast and actor effort covary: diagonal comparisons are not a forecast-only budget effect.',
                 'Three predictions are a pilot; pairwise distances are not independent observations.',
                 'Bootstrap conditions on observed actions and cannot measure unseen support; a degenerate interval is not certainty.',
                 'Wilson intervals include zero-count legal moves and are marginal, not simultaneous confidence for the full distribution.',
                 'Distance to the full empirical pool becomes zero at its own size; it is not evidence of convergence.'])
    save(out/'analysis.json', result)
    return result


async def main(args):
    out = Path(args.run_dir)
    if (out/'protocol.json').exists():
        raise RuntimeError('Existing experiment; no implicit resume or re-run')
    case = json.loads(Path(args.case_file).read_text())
    board = root_board(case)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'case.json',case)
    save(out/'protocol.json',dict(model=MODEL,efforts=EFFORTS,move_now=MOVE,conditions=CONDITIONS,
        predictions_per_effort=3,action_checkpoints=[10,20,40],max_output_tokens=CAP,
        max_new_requests=12+4*3*40,token_limit=args.token_limit,concurrency=args.concurrency,
        repairs=False,normalization=False,retries=0,prior_samples_in_forecast=False,
        initial_history_in_actor=False,selection='Fixed before any new outcomes; no forecast-dependent branch selection',
        gate='Only efforts with at least one fully valid forecast are sampled; report all failures',
        forecast_and_actor_effort='matched per level; not independently manipulated',
        stop='Fixed 40 attempts per branch or token cap; no stopping on favorable TV',
        budget='Unknown-usage calls charged at reserved cap; no silent retry'))
    keypath = Path(args.key_file).expanduser()
    if keypath.stat().st_mode & 0o077:
        raise RuntimeError('Key permissions too broad')
    semaphore = asyncio.Semaphore(args.concurrency)
    budget = Budget(args.token_limit,out/'budget.json')
    nodes = forecast_request(board,'low')[1]
    async with AsyncOpenAI(api_key=keypath.read_text().strip(),base_url='https://api.openai.com/v1',
                           max_retries=0,timeout=1800) as client:
        async def forecast(effort, index):
            folder = out/'forecasts'/effort/f'{index:02d}'
            request,_ = forecast_request(board,effort)
            response, result = await call(client,request,folder,budget,semaphore)
            result['valid'] = False
            if response is not None and result['status']=='completed':
                try:
                    prediction = json.loads(response.output_text)
                    tree,checks = assisted_tree(prediction,MOVE,nodes)
                    save(folder/'prediction.json',prediction)
                    save(folder/'tree.json',tree)
                    result['checks']=checks
                    result['valid']=all(x['valid'] for x in checks.values())
                except (ValueError,KeyError,TypeError) as exc:
                    result['parse_error_type']=type(exc).__name__
            save(folder/'summary.json',result)
        await asyncio.gather(*(forecast(e,i) for i in range(1,4) for e in EFFORTS))
        analysis = analyze(out)
        enabled = [e for e in EFFORTS if analysis['forecast_repeatability'][e]['valid']>0]
        save(out/'forecast_phase_complete.json',dict(enabled=enabled,time=time.time()))
        async def sample(effort, condition, index):
            folder=out/'samples'/effort/condition/f'{index:03d}'
            request=action_request(nodes[condition],MODEL,effort,CAP)
            response,result=await call(client,request,folder,budget,semaphore)
            result['valid']=False
            if response is not None and result['status']=='completed':
                answer=response.output_text.strip()
                result['answer']=answer
                if answer in {m.uci() for m in nodes[condition].legal_moves}:
                    result.update(valid=True,move=answer)
            save(folder/'summary.json',result)
        previous=0
        for target in [10,20,40]:
            await asyncio.gather(*(sample(e,c,i) for i in range(previous+1,target+1)
                                  for c in CONDITIONS for e in enabled))
            analyze(out)
            save(out/f'checkpoint_{target}.json',dict(time=time.time(),charged_tokens=budget.charged))
            previous=target
            if budget.charged+CAP+20000>budget.limit:
                break
        save(out/'completion.json',dict(time=time.time(),reported_tokens=budget.reported,
             conservative_charged_tokens=budget.charged,requests=budget.requests))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case-file')
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--key-file',default='~/.config/self-prediction-game/openai_api_key')
    parser.add_argument('--token-limit',type=int,default=3000000)
    parser.add_argument('--concurrency',type=int,default=6)
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    if args.analyze_only:
        analyze(Path(args.run_dir))
    else:
        if not args.case_file:parser.error('--case-file is required for live runs')
        asyncio.run(main(args))
