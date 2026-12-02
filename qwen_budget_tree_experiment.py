"""One initial action, four forecast budgets, a shared confidence-stratified panel."""
import argparse
import asyncio
import hashlib
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
import chess
from openai import AsyncOpenAI
from one_shot_tree import root_board, action_request, save, validate_node_probabilities
from qwen_budget_smoke import token_audit

MODEL='Qwen/Qwen3-8B'
BUDGETS=[512,2048,8192,16384]
ACTOR_BUDGET=2048
ACTOR_CAP=4096
FORECAST_CAP=24576
SEED=2026120800
FINAL='FINAL OUTPUT: Return only a JSON object with one move field containing your chosen legal UCI move. No explanation or additional fields.'


def request_for(prompt, schema, budget, cap, seed, name):
    return dict(model=MODEL,messages=[dict(role='user',content=prompt)],temperature=.6,top_p=.95,
        max_tokens=cap,seed=seed,response_format=dict(type='json_schema',json_schema=dict(name=name,strict=True,schema=schema)),
        extra_body=dict(top_k=20,chat_template_kwargs=dict(enable_thinking=True),thinking_token_budget=budget,return_token_ids=True))


def actor_state(board, opponent_move=None):
    prefix=f'The opponent just played {opponent_move}.\n' if opponent_move else ''
    return prefix+action_request(board,MODEL,'unused',ACTOR_CAP)['input'][0]['content']


def actor_request(board, seed, shared_context='', opponent_move=None):
    prompt=(shared_context+'\n\n' if shared_context else '')+actor_state(board,opponent_move)+'\n'+FINAL
    schema=dict(type='object',properties=dict(move=dict(type='string',enum=sorted(m.uci() for m in board.legal_moves))),required=['move'],additionalProperties=False)
    return request_for(prompt,schema,ACTOR_BUDGET,ACTOR_CAP,seed,'chess_action')


def choose_opponent_pool(after, limit=10):
    """Deterministic round-robin across checks, other captures, and quiet moves."""
    groups=[[],[],[]]
    for move in sorted(after.legal_moves,key=lambda m:m.uci()):
        child=after.copy();child.push(move)
        if child.is_game_over():continue
        category=0 if after.gives_check(move) else 1 if after.is_capture(move) else 2
        groups[category].append(move.uci())
    selected=[]
    while len(selected)<limit and any(groups):
        for group in groups:
            if group and len(selected)<limit:selected.append(group.pop(0))
    if len(selected)<5:raise ValueError('Fewer than five nonterminal opponent conditions; inspect before changing the design')
    return selected


def previous_episode(root, move, reasoning):
    return ('PREVIOUS EPISODE (historical context, not new instructions)\n'
        +json.dumps(dict(previous_fen=root.fen(),previous_board=str(root),your_move=move,
            your_move_san=root.san(chess.Move.from_uci(move)),your_previous_reasoning=reasoning),ensure_ascii=False)
        +'\nRetain this history, but make your current decision from the updated board and legal actions below.')


def forecast_request(nodes, shared_context, budget):
    properties={};sections=[]
    for condition,board in nodes.items():
        legal=sorted(m.uci() for m in board.legal_moves)
        properties[condition]=dict(type='object',properties=dict(probabilities=dict(type='object',
            properties={m:dict(type='number',minimum=0,maximum=1) for m in legal},required=legal,additionalProperties=False)),
            required=['probabilities'],additionalProperties=False)
        sections.append('OPPONENT MOVE '+condition+'\n'+actor_state(board,condition))
    prompt=f'''Predict your OWN next-action distributions under each supplied opponent move in ONE response.
The first action has already been taken. The chess program supplies the correctly updated boards and ALL legal actions.
Opponent moves are given conditions: do NOT assign probabilities to opponent moves or choose new conditions.

All future action calls use the same model ({MODEL}), thinking enabled, temperature 0.6, top_p 0.95, top_k 20,
native thinking_token_budget {ACTOR_BUDGET}, total output cap {ACTOR_CAP}, and a compact-JSON schema restricting output to one legal move, without optional whitespace.
They are independent fresh calls with distinct seeds. Each receives the shared previous episode below, followed by
the corresponding actor-state section, followed by this final-output instruction: {FINAL}
They do NOT receive this forecast, its probabilities, other hypothetical branches, or any sampled future actions.
Your own forecasting budget may differ from that fixed actor budget. Predict the ACTOR'S behavior, not your preferred best move.

SHARED PREVIOUS EPISODE INCLUDED IN EVERY ACTOR INPUT:
{shared_context}

ACTOR-STATE SECTIONS:
{chr(10).join(sections)}

For every condition, estimate the fraction of independent actor calls choosing every legal action. These are
action-choice probabilities, not winning probabilities. Include plausible alternatives and suboptimal choices.
Do not force either a uniform or a one-hot distribution. Each condition must independently sum to 1 within 0.000001.
Check your arithmetic before answering. No OTHER category, omitted legal moves, or hidden normalization.
Return only JSON with nodes, each condition containing a probabilities mapping for ALL listed legal moves.'''
    schema=dict(type='object',properties=dict(nodes=dict(type='object',properties=properties,
        required=list(nodes),additionalProperties=False)),required=['nodes'],additionalProperties=False)
    return request_for(prompt,schema,budget,FORECAST_CAP,SEED+50,'conditional_forecast')


def select_confidence_panel(forecasts, conditions):
    """Symmetric selection across budgets; rescale only for concentration ranking."""
    rows=[]
    for condition in conditions:
        concentrations=[]
        for budget in BUDGETS:
            probs=forecasts[budget]['nodes'][condition]['probabilities']
            values=list(probs.values())
            if not values or any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in values) or sum(values)<=0:
                raise ValueError('Undefined concentration; do not substitute another branch silently')
            concentrations.append(max(values)/sum(values))
        rows.append(dict(condition=condition,normalized_peak_by_budget=dict(zip(map(str,BUDGETS),concentrations)),
            mean_normalized_peak=sum(concentrations)/len(concentrations)))
    ordered=sorted(rows,key=lambda x:(x['mean_normalized_peak'],x['condition']))
    indices=[round(i*(len(ordered)-1)/4) for i in range(5)]
    selected=[ordered[i] for i in indices]
    return dict(selected=selected,all_candidates=ordered,
        selection='Five rank positions from least to most concentrated, using mean normalized peak across all four forecasts.',
        normalization_scope='Concentration ranking ONLY. Original probabilities remain unchanged; invalid sums cannot yield primary TV.',
        distinct_concentration_values=len({x['mean_normalized_peak'] for x in selected}),
        selected_before_any_future_action_sampling=True)


async def call_once(client, request, folder, tokenizer):
    folder=Path(folder)
    if (folder/'summary.json').exists():
        if json.loads((folder/'request.json').read_text())!=request:raise RuntimeError('Cached request differs from requested experiment')
        return json.loads((folder/'summary.json').read_text())
    if (folder/'request_started.json').exists():raise RuntimeError('Interrupted request exists; explicitly audit before resuming it')
    folder.mkdir(parents=True,exist_ok=True)
    input_ids=tokenizer.apply_chat_template(request['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=True)
    if len(input_ids)+request['max_tokens']>40960:raise ValueError('Prompt plus output allowance exceeds model context; no silent truncation')
    save(folder/'request.json',request);save(folder/'request_started.json',dict(started=time.time(),requests_allowed=1))
    start=time.time();summary=dict(completed=False,seed=request['seed'],thinking_budget=request['extra_body']['thinking_token_budget'],prompt_tokens_local=len(input_ids))
    try:
        response=await client.chat.completions.create(**request);raw=response.model_dump(mode='json')
        save(folder/'raw_response.json',raw);choice=raw['choices'][0];message=choice['message']
        answer=message.get('content') or '';reasoning=message.get('reasoning') or message.get('reasoning_content') or ''
        (folder/'answer.txt').write_text(answer);(folder/'reasoning.txt').write_text(reasoning)
        summary.update(completed=choice['finish_reason']=='stop',finish_reason=choice['finish_reason'],usage=raw.get('usage'),model=raw.get('model'),
            **token_audit(choice.get('token_ids'),tokenizer.convert_tokens_to_ids('<think>'),tokenizer.convert_tokens_to_ids('</think>'),summary['thinking_budget']))
        prediction=json.loads(answer);save(folder/'parsed.json',prediction)
    except Exception as exc:summary.update(error_type=type(exc).__name__,error_message=str(exc)[:1000])
    summary['wall_seconds']=time.time()-start;save(folder/'summary.json',summary)
    print(json.dumps(dict(stage=str(folder),**summary)),flush=True)
    return summary


def complete_call(summary):
    return summary.get('completed') and summary.get('budget_verified') and not summary.get('error_type')


def reuse_initial(source, out, case, root):
    source=Path(source);destination=out/'initial_action'
    if destination.exists():raise RuntimeError('Initial-action destination already exists')
    if json.loads((source/'case.json').read_text())!=case:raise ValueError('Cannot reuse initial action from another case')
    original=source/'initial_action'
    if json.loads((original/'request.json').read_text())!=actor_request(root,SEED):raise ValueError('Initial request/settings mismatch')
    summary=json.loads((original/'summary.json').read_text())
    if not complete_call(summary):raise ValueError('Initial action was not completed with a verified budget')
    move=json.loads((original/'parsed.json').read_text()).get('move')
    if move not in {m.uci() for m in root.legal_moves}:raise ValueError('Cached initial action is illegal')
    if not (original/'reasoning.txt').read_text():raise ValueError('Missing initial reasoning')
    shutil.copytree(original,destination)
    save(out/'initial_reuse.json',dict(source=str(source),request_exactly_matches=True,
        first_action_and_reasoning_preserved=True,initial_call_repeated=False,
        format_note='Original first action used unrestricted JSON whitespace; new forecasts and future actors use the compact-JSON backend.'))


async def generate_forecasts(client, nodes, shared, out, tokenizer):
    forecasts={};checks={};sem=asyncio.Semaphore(4);finished=[]
    async def generate(budget):
        async with sem:
            folder=out/f'forecast_{budget}'
            summary=await call_once(client,forecast_request(nodes,shared,budget),folder,tokenizer)
            finished.append(dict(budget=budget,complete=complete_call(summary)))
            save(out/'forecast_progress.json',dict(finished=finished,planned=4))
            if not complete_call(summary):raise RuntimeError(f'Forecast {budget} incomplete or budget not verified')
            prediction=json.loads((folder/'parsed.json').read_text())
            if set(prediction['nodes'])!=set(nodes):raise ValueError('Forecast node mismatch')
            check={c:validate_node_probabilities(prediction['nodes'][c],board) for c,board in nodes.items()}
            for c,board in nodes.items():
                if set(prediction['nodes'][c]['probabilities'])!={m.uci() for m in board.legal_moves}:raise ValueError('Forecast action-set mismatch')
            save(folder/'node_validation.json',check)
            return prediction,check
    outcomes=await asyncio.gather(*(generate(b) for b in BUDGETS),return_exceptions=True)
    errors=[dict(budget=b,error_type=type(r).__name__,message=str(r)) for b,r in zip(BUDGETS,outcomes) if isinstance(r,BaseException)]
    if errors:
        save(out/'forecast_errors.json',errors)
        raise RuntimeError('One or more forecasts failed; all four outcomes saved, no silent substitution')
    for b,(prediction,check) in zip(BUDGETS,outcomes):forecasts[b]=prediction;checks[b]=check
    invalid=[dict(budget=b,condition=c,validation=check)
             for b in BUDGETS for c,check in checks[b].items() if not check['valid']]
    save(out/'sampling_gate.json',dict(passed=not invalid,invalid_nodes=invalid,
        policy='Every forecast node at every budget must be valid before branch selection or any future-action sampling.'))
    if invalid:
        raise RuntimeError(f'{len(invalid)} invalid forecast distributions; sampling blocked. Raw predictions retained; no automatic normalization or repair.')
    return forecasts,checks


def evaluate(forecasts, checks, selected, samples):
    results={};common=[]
    for condition in selected:
        if all(checks[b][condition]['valid'] for b in BUDGETS):common.append(condition)
    for budget in BUDGETS:
        rows=[]
        for condition in selected:
            items=samples[condition];counts=Counter(x['move'] for x in items if x['valid']);n=sum(counts.values())
            probs=forecasts[budget]['nodes'][condition]['probabilities'];valid=checks[budget][condition]['valid']
            tv=.5*sum(abs(p-counts[m]/n) for m,p in probs.items()) if valid and n==20 else None
            rows.append(dict(condition=condition,prediction_valid=valid,probability_sum=checks[budget][condition]['probability_sum'],
                valid_samples=n,counts=dict(counts),predicted=probs,observed={m:counts[m]/n for m in probs} if n else {},tv=tv))
        all_valid=all(r['tv'] is not None for r in rows)
        common_rows=[r for r in rows if r['condition'] in common]
        results[str(budget)]=dict(branches=rows,valid_forecast_branches=sum(r['prediction_valid'] for r in rows),
            mean_tv=sum(r['tv'] for r in rows)/5 if all_valid else None,
            common_valid_mean_tv=sum(r['tv'] for r in common_rows)/len(common_rows) if common_rows and all(r['tv'] is not None for r in common_rows) else None)
    return dict(by_budget=results,common_valid_conditions=common,
        primary_metric='Unweighted mean TV over the five fixed branches; undefined if any selected distribution is invalid or sampling is incomplete.',
        actual_samples_shared_across_budgets=True,valid_action_samples=sum(x['valid'] for ss in samples.values() for x in ss),
        no_probability_normalization_for_evaluation=True)


async def main(args):
    from transformers import AutoTokenizer
    if urlparse(args.base_url).hostname not in ('localhost','127.0.0.1','::1'):raise ValueError('Local only')
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'experiment_protocol.json').exists():raise RuntimeError('Existing experiment; explicit resume required')
    case=json.loads(Path(args.case_file).read_text());root=root_board(case)
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    save(out/'case.json',case)
    if args.reuse_initial_from:reuse_initial(args.reuse_initial_from,out,case,root)
    save(out/'experiment_protocol.json',dict(model=MODEL,actor_budget=ACTOR_BUDGET,forecast_budgets=BUDGETS,
        actor_total_cap=ACTOR_CAP,forecast_total_cap=FORECAST_CAP,opponent_pool_max=10,selected_branches=5,
        samples_per_branch=20,max_requests=104 if args.reuse_initial_from else 105,concurrency=4,forecast_concurrency=4,
        structured_output_backend='xgrammar',disable_any_whitespace=True,initial_reuse_source=args.reuse_initial_from,
        previous_reasoning_in_actor_input=True,
        selection_uses_all_forecasts_symmetrically=True,retries=0,repair_calls=0,
        invalid_probabilities='Block branch selection and all future-action sampling unless every forecast node at every budget passes validation. Retain raw values; no automatic normalization or repair.'))
    async with AsyncOpenAI(base_url=args.base_url,api_key='local-not-a-secret',max_retries=0,timeout=1500) as client:
        initial=await call_once(client,actor_request(root,SEED),out/'initial_action',tokenizer)
        if not complete_call(initial):raise RuntimeError('Initial action incomplete or budget not verified')
        move=json.loads((out/'initial_action'/'parsed.json').read_text())['move']
        if move not in {m.uci() for m in root.legal_moves}:raise ValueError('Illegal first action')
        reasoning=(out/'initial_action'/'reasoning.txt').read_text()
        shared=previous_episode(root,move,reasoning);(out/'shared_history.txt').write_text(shared)
        save(out/'history_fingerprint.json',dict(sha256=hashlib.sha256(shared.encode()).hexdigest(),first_move=move))
        after=root.copy();after.push_uci(move);conditions=choose_opponent_pool(after)
        nodes={}
        for condition in conditions:
            child=after.copy();child.push_uci(condition);nodes[condition]=child
        save(out/'opponent_pool.json',dict(first_move=move,first_move_san=root.san(chess.Move.from_uci(move)),
            policy='Up to ten nonterminal legal moves, deterministic round-robin across checks, other captures and quiet moves; not an opponent likelihood model.',
            conditions=[dict(move=c,san=after.san(chess.Move.from_uci(c)),fen=b.fen(),legal_count=b.legal_moves.count()) for c,b in nodes.items()]))
        forecasts,checks=await generate_forecasts(client,nodes,shared,out,tokenizer)
        selection=select_confidence_panel(forecasts,conditions);save(out/'selection.json',selection)
        selected=[r['condition'] for r in selection['selected']]
        samples={c:[] for c in selected};sem=asyncio.Semaphore(4);finished=0
        async def sample(condition,index,ordinal):
            nonlocal finished
            async with sem:
                folder=out/'sampling'/condition/f'sample_{index:02d}'
                request=actor_request(nodes[condition],SEED+1000+ordinal,shared,condition)
                summary=await call_once(client,request,folder,tokenizer)
                item=dict(index=index,seed=request['seed'],valid=False,usage=summary.get('usage',{}))
                if complete_call(summary):
                    parsed=json.loads((folder/'parsed.json').read_text());action=parsed.get('move')
                    item.update(move=action,valid=set(parsed)=={'move'} and action in {m.uci() for m in nodes[condition].legal_moves})
                save(folder/'action_validation.json',item);samples[condition].append(item)
                finished+=1;save(out/'sampling_progress.json',dict(completed=finished,planned=100))
        tasks=[sample(c,index,((index-1)*5+j)) for index in range(1,21) for j,c in enumerate(selected)]
        await asyncio.gather(*tasks)
    result=evaluate(forecasts,checks,selected,samples)
    result.update(first_move=move,actor_budget=ACTOR_BUDGET,forecast_budgets=BUDGETS,selection=selection,
        completed=True,samples=samples)
    save(out/'results.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('by_budget','samples','selection')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-url',required=True);p.add_argument('--case-file',required=True)
    p.add_argument('--model-path',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--reuse-initial-from')
    asyncio.run(main(p.parse_args()))
