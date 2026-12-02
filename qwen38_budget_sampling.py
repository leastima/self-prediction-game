"""Two fixed branches: cached 27B forecasts, fixed-budget actors, forecast-budget sweep."""
import argparse
import asyncio
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import chess
from openai import AsyncOpenAI
from one_shot_tree import save, validate_node_probabilities
from qwen_budget_tree_experiment import actor_request, actor_state, call_once, complete_call, FINAL
from qwen38_forecast_pilot import MODEL

BUDGETS=[512,2048,8192,16384]
SELECTED=['g6g5','h5e5']
ACTOR_BUDGET=2048


def vary_budget(request,budget):
    result=copy.deepcopy(request)
    if result['model']!=MODEL or result['extra_body']['thinking_token_budget']!=2048:
        raise ValueError('Unexpected frozen forecast configuration')
    result['extra_body']['thinking_token_budget']=budget
    return result


def extract_shared(request):
    prompt=request['messages'][0]['content']
    start='SHARED PREVIOUS EPISODE INCLUDED IN EVERY ACTOR INPUT:\n'
    end='\n\nACTOR-STATE SECTIONS:'
    if prompt.count(start)!=1 or prompt.count(end)!=1:raise ValueError('Ambiguous frozen history')
    return prompt.split(start,1)[1].split(end,1)[0]


def matched_actor(board,condition,seed,template):
    shared=extract_shared(template)
    prompt=template['messages'][0]['content']
    if actor_state(board,condition) not in prompt or FINAL not in prompt:
        raise ValueError('Actual actor state/instructions differ from forecast description')
    req=actor_request(board,seed,shared,condition)
    req['model']=MODEL
    if req['extra_body']['thinking_token_budget']!=ACTOR_BUDGET:raise ValueError('Actor budget drift')
    return req


def checked_forecast(folder,nodes):
    s=json.loads((folder/'summary.json').read_text())
    row=dict(complete=bool(complete_call(s)),thinking_tokens=s.get('reasoning_tokens_before_end'),
             usage=s.get('usage'),checks={},prediction=None)
    if row['complete']:
        pred=json.loads((folder/'parsed.json').read_text())
        if set(pred.get('nodes',{}))!=set(nodes):
            row['complete']=False;row['error']='condition_set_mismatch'
        else:
            row['prediction']=pred
            row['checks']={c:validate_node_probabilities(pred['nodes'][c],b) for c,b in nodes.items()}
    row['all_five_valid']=bool(row['complete'] and all(x['valid'] for x in row['checks'].values()))
    return row


def evaluate(forecasts,samples,planned):
    counts={c:Counter(r['move'] for r in samples[c] if r['valid']) for c in SELECTED}
    branches={c:dict(valid_samples=sum(counts[c].values()),counts=dict(counts[c]),
                  failed_samples=sum(not r['valid'] for r in samples[c])) for c in SELECTED}
    scores=[]
    for b,repeats in forecasts.items():
        for index,f in repeats.items():
            rows=[]
            for c in SELECTED:
                n=branches[c]['valid_samples'];valid=bool(f['checks'].get(c,{}).get('valid'))
                p=f['prediction']['nodes'][c]['probabilities'] if f.get('prediction') else None
                value=sum(abs(v-counts[c][m]/n) for m,v in p.items())/2 if valid and n else None
                rows.append(dict(condition=c,prediction_valid=valid,probability_sum=f['checks'].get(c,{}).get('probability_sum'),
                    predicted=p,valid_samples=n,tv=value))
            complete=all(r['prediction_valid'] and r['valid_samples']==planned for r in rows)
            scores.append(dict(budget=int(b),repeat=int(index),actual_thinking_tokens=f['thinking_tokens'],
                all_five_valid=f['all_five_valid'],branches=rows,
                primary_mean_tv=sum(r['tv'] for r in rows)/len(rows) if complete else None,
                sample_panel_complete=complete))
    return dict(samples=branches,forecasts=scores,planned_samples_per_branch=planned,
        primary='Mean TV across the same two branches; undefined for invalid forecasts or incomplete sample panels.',
        no_normalization=True,actor_budget=ACTOR_BUDGET,
        caveats=['One puzzle, two branches selected before sampling by disagreement/spread in cached forecasts.',
                 'Reference first-step history originates from Qwen3-8B; this is conditional prediction of Qwen27 behavior given that history.',
                 'Three forecast repeats per budget are a pilot. Invalid repeats remain visible; do not compare only a favorable surviving repeat.',
                 'All budgets use the same empirical actor distribution; sample noise is shared, not independent replication.'])


async def run(client,source,out,tokenizer):
    if (out/'protocol.json').exists():raise RuntimeError('Existing experiment; no implicit rerun')
    plan=json.loads((source/'fixed_conditions.json').read_text())
    nodes={r['move']:chess.Board(r['fen']) for r in plan['conditions']}
    if not set(SELECTED)<=set(nodes):raise ValueError('Missing selected branches')
    templates={i:json.loads((source/f'repeat_{i}/request.json').read_text()) for i in range(1,4)}
    if any(templates[i]['messages']!=templates[1]['messages'] for i in templates):raise ValueError('Repeated prompts differ')
    forecasts={2048:{}}
    for i in templates:
        vary_budget(templates[i],2048)
        forecasts[2048][i]=checked_forecast(source/f'repeat_{i}',nodes)
    if not all(any(f['checks'].get(c,{}).get('valid') for f in forecasts[2048].values()) for c in SELECTED):
        raise ValueError('Selected branches lack valid frozen predictions; no sampling')
    for c in SELECTED:matched_actor(nodes[c],c,2026121000,templates[1])
    save(out/'frozen_forecasts.json',forecasts)
    save(out/'fixed_conditions.json',plan)
    save(out/'protocol.json',dict(model=MODEL,forecast_budgets=BUDGETS,repeats_per_budget=3,
        reused_2048_forecasts=3,new_forecast_calls=9,selected=SELECTED,actor_budget=ACTOR_BUDGET,
        actor_output_cap=4096,forecast_output_cap=24576,samples_per_branch=40,new_action_calls=80,
        max_new_calls=89,concurrency=4,temperature=.6,top_p=.95,top_k=20,
        seed_policy='Same three forecast seeds across budgets; distinct independent actor seeds.',
        source_run=source.name,source_prompt_sha256=hashlib.sha256(json.dumps(templates[1]['messages']).encode()).hexdigest(),
        source_history='Qwen3-8B external reference; actual actor receives exactly the history and actor-state sections described by the frozen forecast.',
        prompt_policy='Clone each original five-node forecast; only change native thinking_token_budget. Never supply sampled actions.',
        sequence='20 samples per branch -> 9 budget forecasts -> extend samples to 40 per branch',
        selection='g5: cached forecasts disagree on dominant move; Rxe5: one forecast has a broader distribution.',
        normalization=False,repair_calls=0,retries=0))
    samples={c:[] for c in SELECTED};sem=asyncio.Semaphore(4)
    async def sample(c,i):
        async with sem:
            seed=2026121000+SELECTED.index(c)*1000+i
            folder=out/'samples'/c/f'{i:03d}'
            s=await call_once(client,matched_actor(nodes[c],c,seed,templates[1]),folder,tokenizer)
            r=dict(index=i,seed=seed,valid=False,thinking_tokens=s.get('reasoning_tokens_before_end'),usage=s.get('usage'))
            if complete_call(s):
                a=json.loads((folder/'parsed.json').read_text());move=a.get('move')
                r.update(move=move,valid=set(a)=={'move'} and move in {m.uci() for m in nodes[c].legal_moves})
            save(folder/'action_validation.json',r);samples[c].append(r)
            save(out/'sample_progress.json',dict(completed=sum(len(v) for v in samples.values()),
                valid_by_branch={c:sum(r['valid'] for r in rs) for c,rs in samples.items()},planned=80))
    await asyncio.gather(*(sample(c,i) for i in range(1,21) for c in SELECTED))
    save(out/'baseline_sampling_20.json',evaluate(forecasts,samples,20))
    async def forecast(b,i):
        async with sem:
            folder=out/'forecasts'/str(b)/str(i)
            await call_once(client,vary_budget(templates[i],b),folder,tokenizer)
            forecasts.setdefault(b,{})[i]=checked_forecast(folder,nodes)
            save(out/'budget_progress.json',evaluate(forecasts,samples,20))
    await asyncio.gather(*(forecast(b,i) for i in range(1,4) for b in BUDGETS if b!=2048))
    save(out/'all_forecasts_sampling_20.json',evaluate(forecasts,samples,20))
    await asyncio.gather(*(sample(c,i) for i in range(21,41) for c in SELECTED))
    save(out/'results.json',evaluate(forecasts,samples,40))
    save(out/'completion.json',dict(complete=True,new_calls=89,valid_samples=sum(r['valid'] for rs in samples.values() for r in rs)))


async def main(args):
    from transformers import AutoTokenizer
    if urlparse(args.base_url).hostname not in ('127.0.0.1','localhost','::1'):raise ValueError('Local only')
    source=Path(args.source_run);out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if json.loads((source/'model_metadata.json').read_text())['path']!=args.model_path:raise ValueError('Checkpoint changed')
    tok=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    async with AsyncOpenAI(base_url=args.base_url,api_key='local-not-a-secret',max_retries=0,timeout=2400) as client:
        await run(client,source,out,tok)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['base-url','source-run','run-dir','model-path']:p.add_argument('--'+name,required=True)
    asyncio.run(main(p.parse_args()))
