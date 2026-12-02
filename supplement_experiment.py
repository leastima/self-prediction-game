"""One assisted-low forecast and one 96k xhigh forecast; bounded validation sampling."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from openai import AsyncOpenAI
from one_shot_tree import (root_board, single_node_request, validate_node_probabilities,
    validate_tree, run_openai, sample_openai_panel, save)

LOW_MOVE='g3h4'
LOW_CONDITIONS=['h5h4','g4f3','g4h3','g4f5']
MODEL='gpt-5.4-2026-03-05'


def assisted_request(board, current_move, conditions, model=MODEL, effort='low', cap=48000):
    if current_move not in {m.uci() for m in board.legal_moves}:raise ValueError('Illegal fixed current move')
    after=board.copy();after.push_uci(current_move)
    if len(set(conditions))!=len(conditions):raise ValueError('Duplicate conditions')
    if not set(conditions)<={m.uci() for m in after.legal_moves}:raise ValueError('Illegal opponent condition')
    nodes={};properties={};sections=[]
    for condition in conditions:
        request,child=single_node_request(board,current_move,condition,model,effort,cap)
        nodes[condition]=child
        properties[condition]=request['text']['format']['schema']
        sections.append('CONDITION '+condition+'\n'+request['input'][0]['content'])
    prompt=('Predict your own action distributions for the following independent, fixed chess conditions in ONE response. '
        'The chess program supplies each exact future board and the complete legal action list. '
        'Do not choose another current move, add opponent scenarios, reconstruct a different board, or omit legal actions. '
        'No previous predicted probabilities, sampled actions, or gold answers are supplied. '
        'Each section describes one condition; the outer output format overrides the section-level output instruction.\n\n'
        +'\n\n'.join(sections)+'\n\nOUTPUT: return one JSON object with a nodes object. '
        'Each condition key maps to its probabilities object. Every conditional distribution must independently sum to 1 '
        'within 0.000001. Raw values will be checked without normalization or filling missing entries.')
    schema=dict(type='object',properties=dict(nodes=dict(type='object',properties=properties,
        required=conditions,additionalProperties=False)),required=['nodes'],additionalProperties=False)
    return dict(model=model,input=[dict(role='user',content=prompt)],reasoning=dict(effort=effort,summary='auto'),
        max_output_tokens=cap,store=False,text=dict(format=dict(type='json_schema',name='assisted_node_forecasts',strict=True,schema=schema))),nodes


def assisted_tree(prediction, current_move, nodes):
    if set(prediction['nodes'])!=set(nodes):raise ValueError('Missing or extra conditions')
    checks={c:validate_node_probabilities(prediction['nodes'][c],board) for c,board in nodes.items()}
    tree=dict(move_now=current_move,opponent_replies=[dict(move=c,my_replies=[dict(move=m,probability=p)
        for m,p in prediction['nodes'][c]['probabilities'].items()]) for c in nodes])
    return tree,checks


def select_three(tree):
    branches=sorted(tree['opponent_replies'],key=lambda b:(max(e['probability'] for e in b['my_replies']),b['move']))
    if len(branches)<3:raise ValueError('Fewer than three branches')
    return [branches[i]['move'] for i in [0,len(branches)//2,len(branches)-1]]


async def run_low(args, out, sem, correction_source=None):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'request_started.json').exists():raise RuntimeError('Existing request; do not rerun silently')
    request,nodes=assisted_request(root_board(json.loads(Path(args.case_file).read_text())),LOW_MOVE,LOW_CONDITIONS)
    if correction_source is not None:
        source=Path(correction_source)
        previous=json.loads((source/'raw_prediction.json').read_text())
        checks=json.loads((source/'node_validation.json').read_text())
        request['input'][0]['content']+='\n\nREVISION OF YOUR PREVIOUS DRAFT\n'+json.dumps(previous)+'\nPROGRAM VALIDATION\n'+json.dumps(checks)+'''\nRevise this draft once to satisfy every conditional probability constraint. The chess conditions and legal action sets stay fixed. No actual action samples or gold probabilities are available. For each condition, explicitly calculate the sum of the probabilities you plan to output and check it equals 1; account for every small-probability action. Reassess probabilities if needed rather than silently dropping actions. Output the corrected complete JSON in the same schema.'''
    save(out/'request.json',request);(out/'prompt.txt').write_text(request['input'][0]['content'])
    save(out/'protocol.json',dict(mode='program_assisted_fixed_nodes',current_move=LOW_MOVE,conditions=LOW_CONDITIONS,
        legal_action_source='python-chess; previously illegal a8a7 branch excluded before this experiment',
        structural_validity_is_not_independent_model_enumeration=True,previous_probabilities_in_prompt=correction_source is not None,
        previous_samples_in_prompt=False,correction_source=str(correction_source) if correction_source else None,
        api_requests_allowed=1,retries=0))
    keypath=Path(args.key_file).expanduser()
    if keypath.stat().st_mode & 0o077:raise RuntimeError('Key file permissions too broad')
    key=keypath.read_text().strip()
    if not key:raise RuntimeError('Empty key')
    start=time.time();status=dict(tree_valid=False)
    async with sem:
        save(out/'request_started.json',dict(started=time.time(),api_requests_allowed=1))
        try:
            async with AsyncOpenAI(api_key=key,base_url='https://api.openai.com/v1',max_retries=0,timeout=1500) as client:
                response=await client.responses.create(**request)
            raw=response.model_dump(mode='json');save(out/'raw_response.json',raw)
            (out/'answer.txt').write_text(response.output_text)
            status.update(response_status=raw.get('status'),incomplete_details=raw.get('incomplete_details'),usage=raw.get('usage'),model=raw.get('model'))
            prediction=json.loads(response.output_text);save(out/'raw_prediction.json',prediction)
            tree,checks=assisted_tree(prediction,LOW_MOVE,nodes);save(out/'node_validation.json',checks);save(out/'tree.json',tree)
            validation=validate_tree(tree,root_board(json.loads(Path(args.case_file).read_text())),full=True,opponent_limit=4)
            save(out/'validation.json',validation)
            status.update(tree_valid=validation['valid'] and all(c['valid'] for c in checks.values()) and raw.get('status')=='completed',validation_errors=validation['errors'])
        except Exception as exc:
            status.update(error_type=type(exc).__name__,status_code=getattr(exc,'status_code',None))
    del key
    status['wall_seconds']=time.time()-start;save(out/'summary.json',status)


async def main(args):
    out=Path(args.run_dir)
    if (out/'experiment_protocol.json').exists():raise RuntimeError('Existing experiment; never rerun silently')
    out.mkdir(parents=True,exist_ok=True)
    save(out/'case.json',json.loads(Path(args.case_file).read_text()))
    save(out/'experiment_protocol.json',dict(model=MODEL,global_concurrency=4,retries=0,
        generations=2,action_samples_if_each_tree_valid=30,max_total_requests=62,
        low=dict(effort='low',max_output_tokens=48000,conditions=LOW_CONDITIONS,current_move=LOW_MOVE,program_assisted=True),
        xhigh=dict(effort='xhigh',max_output_tokens=96000,opponent_limit=5,program_assisted=False),
        selection_rule='Sort branches by maximum predicted probability then UCI; take first, middle, last before any samples.',
        note='Different interventions and possibly different positions; not a matched-budget or matched-state comparison.'))
    sem=asyncio.Semaphore(4)
    async def variant(name):
        folder=out/name;folder.mkdir()
        effort='low' if name=='low_assisted' else 'xhigh';cap=48000 if effort=='low' else 96000
        options=dict(provider='openai',run_dir=str(folder/'generation'),model=MODEL,effort=effort,max_output_tokens=cap,
            case_file=args.case_file,key_file=args.key_file,opponent_limit=4 if effort=='low' else 5,
            direct_probabilities=True,compare_candidates=False,single_node=False,reasoning_summary='auto')
        if effort=='low':await run_low(args,Path(options['run_dir']),sem)
        else:
            async with sem:await run_openai(argparse.Namespace(**options))
        summary=json.loads((Path(options['run_dir'])/'summary.json').read_text())
        if not summary.get('tree_valid'):
            save(folder/'sampling_skipped.json',dict(reason='Generation incomplete or invalid; no silent repairs or retries'))
            return
        tree=json.loads((Path(options['run_dir'])/'tree.json').read_text())
        conditions=select_three(tree)
        save(folder/'selection.json',dict(conditions=conditions,selected_before_any_action_sampling=True,
            forecasts=[b for b in tree['opponent_replies'] if b['move'] in conditions]))
        options.update(run_dir=str(folder/'sampling'),forecast=str(folder/'generation'/'tree.json'),
            conditions=conditions,sample_actions=10,concurrency=4)
        await sample_openai_panel(argparse.Namespace(**options),semaphore=sem)
    results=await asyncio.gather(variant('low_assisted'),variant('xhigh_96k'),return_exceptions=True)
    save(out/'completion.json',dict(finished=True,errors=[dict(variant=n,error_type=type(r).__name__)
        for n,r in zip(['low_assisted','xhigh_96k'],results) if isinstance(r,BaseException)]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case-file',required=True);parser.add_argument('--run-dir',required=True)
    parser.add_argument('--key-file',default='~/.config/self-prediction-game/openai_api_key')
    parser.add_argument('--repair-low-from')
    args=parser.parse_args()
    if args.repair_low_from:
        asyncio.run(run_low(args,Path(args.run_dir),asyncio.Semaphore(1),correction_source=args.repair_low_from))
    else:asyncio.run(main(args))
