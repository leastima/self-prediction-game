"""Bounded Qwen forecast + action-only sampling, using program-supplied boards."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from urllib.parse import urlparse
from openai import AsyncOpenAI
from one_shot_tree import root_board, save, validate_tree, sample_action_panel
from supplement_experiment import assisted_request, assisted_tree, select_three, LOW_MOVE, LOW_CONDITIONS

MODEL = 'Qwen/Qwen3-8B'


def forecast_request(board, seed, previous=None, errors=None):
    source, nodes = assisted_request(board, LOW_MOVE, LOW_CONDITIONS, MODEL, 'low', 32768)
    prompt = source['input'][0]['content'].replace('reasoning effort low, provider-default sampling',
        'thinking enabled, temperature 0.6, top_p 0.95, top_k 20')
    if previous is not None:
        prompt += ('\n\nPREVIOUS DRAFT\n' + previous + '\nPROGRAM VALIDATION\n' + json.dumps(errors)
            + '\nRevise this draft once. Calculate each conditional probability sum explicitly before returning '
            'the complete corrected JSON. Do not omit legal actions. No observed action samples are available.')
    request = dict(model=MODEL, messages=[dict(role='user', content=prompt)],
        temperature=0.6, top_p=0.95, max_tokens=32768, seed=seed,
        extra_body=dict(top_k=20, chat_template_kwargs=dict(enable_thinking=True)),
        response_format=dict(type='json_schema', json_schema=dict(name='assisted_node_forecasts', strict=True,
            schema=source['text']['format']['schema'])))
    return request, nodes


async def main(args):
    if urlparse(args.base_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Local server only')
    out = Path(args.run_dir); out.mkdir(parents=True, exist_ok=True)
    if (out/'experiment_protocol.json').exists(): raise RuntimeError('Existing experiment; do not silently rerun')
    case = json.loads(Path(args.case_file).read_text()); board = root_board(case)
    save(out/'case.json', case)
    save(out/'experiment_protocol.json', dict(model=MODEL, current_move=LOW_MOVE, conditions=LOW_CONDITIONS,
        program_supplies_boards_and_all_legal_actions=True, structural_validity_is_not_independent_model_enumeration=True,
        initial_move_fixed_from_previous_run=True, thinking=True, temperature=0.6, top_p=0.95, top_k=20,
        max_output_tokens=32768, seed=args.seed, max_forecast_calls=2, max_action_calls=30, retries=0,
        probability_normalization='none', action_prompt='identical content to OpenAI action_request',
        selection_rule='Sort by maximum predicted probability then UCI; first, middle, last before sampling',
        concurrency=4, no_observed_samples_in_forecast=True))
    start = time.time(); previous = None; errors = None; tree = None; usage = []; valid = False
    async with AsyncOpenAI(base_url=args.base_url, api_key='local-not-a-secret', max_retries=0, timeout=1500) as client:
        for attempt in range(2):
            folder = out/f'forecast_{attempt+1}'; folder.mkdir()
            request, nodes = forecast_request(board, args.seed+attempt, previous, errors)
            save(folder/'request.json', request)
            t = time.time(); summary = dict(valid=False)
            save(folder/'request_started.json', dict(started=t, requests_allowed=1))
            try:
                response = await client.chat.completions.create(**request)
                raw = response.model_dump(mode='json'); save(folder/'raw_response.json', raw)
                choice = raw['choices'][0]; previous = choice['message'].get('content') or ''
                (folder/'answer.txt').write_text(previous)
                usage.append(raw.get('usage') or {})
                summary.update(finish_reason=choice['finish_reason'], usage=raw.get('usage'), model=raw.get('model'))
                prediction = json.loads(previous); save(folder/'raw_prediction.json', prediction)
                tree, checks = assisted_tree(prediction, LOW_MOVE, nodes)
                save(folder/'node_validation.json', checks); save(folder/'tree.json', tree)
                validation = validate_tree(tree, board, full=True, opponent_limit=4)
                save(folder/'validation.json', validation)
                errors = dict(node_checks=checks, tree_errors=validation['errors'])
                valid = choice['finish_reason']=='stop' and validation['valid'] and all(c['valid'] for c in checks.values())
                summary.update(valid=valid, validation=errors)
            except Exception as exc:
                errors = dict(error_type=type(exc).__name__, message=str(exc)[:1000])
                summary.update(errors)
            summary['wall_seconds'] = time.time()-t; save(folder/'summary.json', summary)
            print(json.dumps(summary), flush=True)
            if valid: break
            if not previous: break
    result = dict(forecast_valid=valid, forecast_calls=len(usage),
        forecast_tokens=sum(u.get('total_tokens', 0) for u in usage))
    if valid:
        save(out/'frozen_forecast.json', tree)
        conditions = select_three(tree)
        save(out/'selection.json', dict(conditions=conditions, selected_before_sampling=True))
        options = argparse.Namespace(provider='qwen', base_url=args.base_url, model=MODEL, effort=None,
            run_dir=str(out/'sampling'), case_file=str(out/'case.json'), forecast=str(out/'frozen_forecast.json'),
            conditions=conditions, sample_actions=10, concurrency=4, max_output_tokens=32768,
            opponent_limit=4, seed=args.seed+100)
        await sample_action_panel(options)
        panel = json.loads((out/'sampling'/'panel_summary.json').read_text()); result['sampling'] = panel
        complete = not panel['errors'] and len(panel['branches'])==3 and all(b['valid_samples']==10 for b in panel['branches'])
        result['sampling_complete'] = complete
        result['mean_tv'] = sum(b['total_variation'] for b in panel['branches'])/3 if complete else None
        result['total_tokens'] = result['forecast_tokens']+panel['usage']['total_tokens']
    result['wall_seconds'] = time.time()-start; save(out/'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--base-url',required=True)
    p.add_argument('--case-file',required=True); p.add_argument('--run-dir',required=True)
    p.add_argument('--seed',type=int,default=2026120400)
    asyncio.run(main(p.parse_args()))
