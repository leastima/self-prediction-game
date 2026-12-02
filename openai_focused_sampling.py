"""Extend two preselected medium-effort branches, reusing completed calls.

This is an exploratory sample-size diagnostic selected after seeing pilot outcomes.
Stopping is based on distribution precision/repeatability, never on low forecast TV.
"""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import time

from openai import AsyncOpenAI
from one_shot_tree import action_request, root_board, save
from openai_stability import Budget, CAP, MODEL, call, empirical, forecast_request, quantile, tv, wilson

EFFORT = 'medium'
BRANCHES = ['g4f3', 'h5h4']
CHECKPOINTS = [10, 20, 40, 80, 100]


def summarize(moves, forecasts, previous):
    n = len(moves)
    legal = set(forecasts[0])
    q = empirical(moves)
    counts = Counter(moves)
    intervals = {k: wilson(counts[k], n) for k in sorted(legal)}
    half_width = max((hi-lo)/2 for lo,hi in intervals.values())
    split_tv = tv(empirical(moves[:n//2]), empirical(moves[n//2:])) if n >= 2 else None
    changes = [tv(a['distribution'], b['distribution']) for a,b in zip(previous, previous[1:])]
    if previous:
        changes.append(tv(previous[-1]['distribution'],q))
    checks = dict(at_least_40_valid_samples=n>=40,
                  last_two_checkpoint_shifts_at_most_005=len(changes)>=2 and max(changes[-2:])<=.05+1e-12,
                  disjoint_halves_tv_at_most_010=split_tv is not None and split_tv<=.1+1e-12,
                  all_marginal_wilson_half_widths_at_most_010=half_width<=.1+1e-12)
    rng=random.Random(20261202+n)
    boot=[[] for _ in forecasts]
    if n:
        for _ in range(500):
            draw=empirical(rng.choices(moves,k=n))
            for j,p in enumerate(forecasts):boot[j].append(tv(p,draw))
    return dict(n=n,counts=dict(counts),distribution=q,
                tv_to_forecasts=[tv(p,q) for p in forecasts] if n else [],
                bootstrap_tv_intervals=[[quantile(b,.025),quantile(b,.975)] for b in boot] if n else [],
                marginal_wilson95=intervals,max_marginal_wilson_half_width=half_width,
                disjoint_half_tv=split_tv,checkpoint_distribution_shifts=changes,
                practical_stability_checks=checks,practically_stable=all(checks.values()))


def import_samples(source, out, condition, expected_request):
    imported=[]
    for f in sorted((source/'samples'/EFFORT/condition).glob('*/summary.json')):
        result=json.loads(f.read_text())
        if result.get('status')=='budget_skipped':continue
        actual=json.loads((f.parent/'request.json').read_text())
        if actual != expected_request:
            raise ValueError('Cached actor request differs from the planned request')
        dest=out/'samples'/EFFORT/condition/f'{len(imported)+1:03d}'
        save(dest/'request.json',actual)
        save(dest/'summary.json',dict(result,reused=True,source_relative=str(f.relative_to(source))))
        imported.append(result)
    return imported


async def main(args):
    source=Path(args.source_run);out=Path(args.run_dir)
    if (out/'protocol.json').exists():raise RuntimeError('Existing run: no implicit retries')
    prior=json.loads((source/'budget.json').read_text())
    stopped=json.loads((source/'scope_change_stop.json').read_text())
    prior_charge=max(prior['charged']+prior['reserved'],stopped['conservative_prior_token_charge'])
    remaining=args.total_token_limit-prior_charge
    if remaining<=CAP+20000:raise RuntimeError('Insufficient remaining shared budget')
    case=json.loads((source/'case.json').read_text())
    nodes=forecast_request(root_board(case),EFFORT)[1]
    predictions=[]
    for f in sorted((source/'forecasts'/EFFORT).glob('*/summary.json')):
        r=json.loads(f.read_text())
        if r.get('valid'):
            prediction=json.loads((f.parent/'prediction.json').read_text())
            predictions.append(prediction['nodes'])
            dest=out/'forecasts'/EFFORT/f.parent.name
            save(dest/'summary.json',r);save(dest/'prediction.json',prediction)
    if len(predictions)!=3:raise RuntimeError('Require all three frozen medium forecasts')
    requests={c:action_request(nodes[c],MODEL,EFFORT,CAP) for c in BRANCHES}
    reused={c:import_samples(source,out,c,requests[c]) for c in BRANCHES}
    save(out/'case.json',case)
    protocol=dict(model=MODEL,effort=EFFORT,branches=BRANCHES,checkpoints=CHECKPOINTS,
        source_run=source.name,source_selection='Exploratory: Bf3+ had large pilot error; Rxh4 had mixed actions and forecast discrepancies.',
        frozen_forecasts=3,new_forecasts=0,reused_samples={c:len(r) for c,r in reused.items()},
        max_new_calls=sum(100-len(r) for r in reused.values()),concurrency=6,retries=0,
        total_token_limit=args.total_token_limit,prior_conservative_charge=prior_charge,new_token_limit=remaining,
        stop='At checkpoint: >=40 valid; last two empirical distribution shifts <=.05; disjoint-half TV <=.10; all marginal Wilson half-widths <=.10. Otherwise <=100 attempts or budget cap.',
        caveats=['Selected after observing pilot outcomes; no population-level or budget-effect conclusion.',
                 'Stability rule is a practical pilot heuristic, not a sequential confidence guarantee.',
                 'Wilson intervals are marginal, not simultaneous over actions; repeated looks are descriptive.',
                 'A stable empirical distribution can remain very different from the frozen forecast.',
                 'Bootstrap can miss unseen support; zero variance from identical samples is not certainty.'])
    save(out/'protocol.json',protocol)
    histories={c:[] for c in BRANCHES};reasons={};all_rows={c:list(reused[c]) for c in BRANCHES}
    sem=asyncio.Semaphore(6);budget=Budget(remaining,out/'budget.json')
    keypath=Path(args.key_file).expanduser()
    if keypath.stat().st_mode & 0o077:raise RuntimeError('Key permissions too broad')
    async with AsyncOpenAI(api_key=keypath.read_text().strip(),base_url='https://api.openai.com/v1',
                           max_retries=0,timeout=1800) as client:
        async def one(c,index):
            folder=out/'samples'/EFFORT/c/f'{index:03d}'
            response,result=await call(client,requests[c],folder,budget,sem)
            result['valid']=False
            if response is not None and result['status']=='completed':
                answer=response.output_text.strip();result['answer']=answer
                if answer in {m.uci() for m in nodes[c].legal_moves}:
                    result.update(valid=True,move=answer)
            save(folder/'summary.json',result)
            return result
        for target in CHECKPOINTS:
            jobs=[(c,i) for i in range(1,target+1) for c in BRANCHES
                  if c not in reasons and i>len(all_rows[c])]
            results=await asyncio.gather(*(one(c,i) for c,i in jobs))
            for (c,i),result in zip(jobs,results):all_rows[c].append(result)
            for c in BRANCHES:
                if c in reasons:continue
                moves=[r['move'] for r in all_rows[c] if r.get('valid')]
                row=summarize(moves,[p[c]['probabilities'] for p in predictions],histories[c])
                row.update(checkpoint_attempt_target=target,
                    attempts=sum(r.get('status')!='budget_skipped' for r in all_rows[c]),
                    failures=sum(not r.get('valid') and r.get('status')!='budget_skipped' for r in all_rows[c]),
                    budget_skipped=sum(r.get('status')=='budget_skipped' for r in all_rows[c]))
                histories[c].append(row)
                if row['practically_stable'] and row['failures']==0:reasons[c]='practical_stability_threshold'
                elif row['budget_skipped']:reasons[c]='budget_limit'
                elif target==CHECKPOINTS[-1]:reasons[c]='maximum_attempts_without_confirmed_stability'
            report=dict(histories=histories,stop_reasons=reasons,
                        new_reported_tokens=budget.reported,
                        combined_conservative_charge=prior_charge+budget.charged)
            save(out/'analysis.json',report)
            save(out/f'checkpoint_{target}.json',report)
            print(json.dumps(dict(checkpoint=target,stopped=reasons,
                  valid_samples={c:histories[c][-1]['n'] for c in BRANCHES})),flush=True)
            if len(reasons)==len(BRANCHES):break
        save(out/'completion.json',dict(time=time.time(),stop_reasons=reasons,
              new_requests=budget.requests,new_reported_tokens=budget.reported,
              combined_conservative_charge=prior_charge+budget.charged))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-run',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--total-token-limit',type=int,default=3000000)
    p.add_argument('--key-file',default='~/.config/self-prediction-game/openai_api_key')
    asyncio.run(main(p.parse_args()))
