"""Verify native reasoning limits separately from final-answer completion."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from urllib.parse import urlparse
from openai import AsyncOpenAI
from one_shot_tree import root_board, qwen_action_request, save, validate_tree
from qwen_assisted import forecast_request
from supplement_experiment import assisted_tree, LOW_MOVE
from extract_action_results import extract_final


def token_audit(ids, start_id, end_id, budget):
    if not ids or end_id not in ids:
        return dict(boundary_found=False, budget_verified=False)
    end=ids.index(end_id)
    start=ids.index(start_id)+1 if start_id in ids[:end] else 0
    count=end-start
    return dict(boundary_found=True, reasoning_tokens_before_end=count,
        tokens_after_reasoning_end=len(ids)-end-1,
        budget_verified=count<=budget, budget_boundary_reached=count>=budget-1,
        generated_token_count=len(ids))


async def main(args):
    from transformers import AutoTokenizer
    if urlparse(args.base_url).hostname not in ('localhost','127.0.0.1','::1'):raise ValueError('Local only')
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'budget_protocol.json').exists():raise RuntimeError('Existing smoke test')
    case=json.loads(Path(args.case_file).read_text());root=root_board(case)
    board=root.copy();board.push_uci(LOW_MOVE);board.push_uci('g4h3')
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    start_id=tokenizer.convert_tokens_to_ids('<think>');end_id=tokenizer.convert_tokens_to_ids('</think>')
    budgets=[128,512,2048];cap=16384
    save(out/'budget_protocol.json',dict(model='Qwen/Qwen3-8B',action_budgets=budgets,tree_budget=1024,
        total_generation_cap=cap,condition='g4h3',current_move=LOW_MOVE,max_requests=4,
        note='Infrastructure smoke test, not a quality or consistency comparison.',
        native_parameter='thinking_token_budget',end_marker='</think>',start_token_id=start_id,end_token_id=end_id,
        structured_final_actions=args.structured_actions))
    requests=[]
    for budget in budgets:
        request=qwen_action_request(board,cap,seed=2026120700)
        if args.structured_actions:
            request['messages'][0]['content']+='\nFINAL OUTPUT: Return only a JSON object with one move field containing your chosen legal UCI move. No explanation or additional fields.'
            request['response_format']=dict(type='json_schema',json_schema=dict(name='chess_action',strict=True,
                schema=dict(type='object',properties=dict(move=dict(type='string',enum=sorted(m.uci() for m in board.legal_moves))),
                    required=['move'],additionalProperties=False)))
        request['extra_body'].update(thinking_token_budget=budget,return_token_ids=True)
        requests.append((f'action_{budget}',budget,request,None))
    request,nodes=forecast_request(root,2026120701)
    request['max_tokens']=cap
    request['messages'][0]['content']=request['messages'][0]['content'].replace(
        'maximum output budget 32768','maximum output budget 16384; native thinking_token_budget 512')
    if args.structured_actions:
        for child in nodes.values():
            actor=qwen_action_request(child,cap)['messages'][0]['content']
            request['messages'][0]['content']=request['messages'][0]['content'].replace(actor,
                actor+'\nFINAL OUTPUT: Return only a JSON object with one move field containing your chosen legal UCI move. No explanation or additional fields.')
    request['extra_body'].update(thinking_token_budget=1024,return_token_ids=True)
    requests.append(('tree_1024',1024,request,nodes))
    results=[]
    async with AsyncOpenAI(base_url=args.base_url,api_key='local-not-a-secret',timeout=1500,max_retries=0) as client:
        for name,budget,request,nodes in requests:
            folder=out/name;folder.mkdir();save(folder/'request.json',request)
            t=time.time();summary=dict(name=name,thinking_budget=budget,answer_complete=False)
            try:
                response=await client.chat.completions.create(**request)
                raw=response.model_dump(mode='json');save(folder/'raw_response.json',raw)
                choice=raw['choices'][0];message=choice['message'];answer=message.get('content') or ''
                (folder/'answer.txt').write_text(answer)
                summary.update(finish_reason=choice['finish_reason'],answer_complete=choice['finish_reason']=='stop' and bool(answer.strip()),
                    usage=raw.get('usage'),model=raw.get('model'),
                    **token_audit(choice.get('token_ids'),start_id,end_id,budget))
                reasoning=message.get('reasoning') or message.get('reasoning_content') or ''
                summary['reasoning_field_nonempty']=bool(reasoning)
                summary['reasoning_retokenized_count']=len(tokenizer.encode(reasoning,add_special_tokens=False))
                if nodes is None:
                    if args.structured_actions:
                        parsed=json.loads(answer);move=parsed.get('move')
                        summary['action']=dict(valid=set(parsed)=={'move'} and move in {m.uci() for m in board.legal_moves},move=move,method='structured_json')
                    else:summary['action']=extract_final(answer,{m.uci() for m in board.legal_moves})
                else:
                    prediction=json.loads(answer);tree,checks=assisted_tree(prediction,LOW_MOVE,nodes)
                    save(folder/'tree.json',tree);save(folder/'node_validation.json',checks)
                    validation=validate_tree(tree,root,full=True,opponent_limit=4);save(folder/'validation.json',validation)
                    summary.update(tree_valid=validation['valid'],node_validation=checks)
            except Exception as exc:
                summary.update(error_type=type(exc).__name__,error_message=str(exc)[:1000])
            summary['wall_seconds']=time.time()-t;results.append(summary);save(folder/'summary.json',summary)
            save(out/'budget_results.json',dict(results=results,complete=len(results)==4))
            print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-url',required=True);p.add_argument('--case-file',required=True)
    p.add_argument('--model-path',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--structured-actions',action='store_true')
    asyncio.run(main(p.parse_args()))
