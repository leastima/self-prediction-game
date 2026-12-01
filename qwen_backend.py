"""Local vLLM backend with bounded thinking and a reserved answer phase."""
from urllib.parse import urlparse
from openai import AsyncOpenAI
import chess
import hashlib


def reasoning_text(message):
    """vLLM 0.11.2 can leave an unclosed <think> in content at length."""
    parsed = message.get('reasoning_content') or message.get('reasoning')
    if parsed is not None:
        return parsed
    content = message.get('content') or ''
    if content.lstrip().startswith('<think>'):
        return content.split('<think>', 1)[1].split('</think>', 1)[0]
    raise ValueError('Thinking response has no identifiable reasoning block')


def thinking_prefix(tokenizer, messages):
    prefix = tokenizer.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True, enable_thinking=True)
    # This pinned checkpoint leaves the opening think tag for the model to generate.
    # Other Qwen templates already include it. Accept only these explicit formats.
    if prefix.rstrip().endswith('<|im_start|>assistant'):
        return prefix + '<think>\n'
    if prefix.rstrip().endswith('<think>'):
        return prefix
    raise ValueError('Unexpected Qwen thinking generation prefix')


class LocalResponse:
    def __init__(self, thinking, answer, tokenizer):
        choice = answer['choices'][0]
        self.output_text = choice['text']
        usage = {key: sum(r['usage'][key] for r in (thinking, answer))
                 for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
        reasoning = reasoning_text(thinking['choices'][0]['message'])
        self.record = dict(
            model=answer['model'],
            status='completed' if choice['finish_reason'] == 'stop' else 'incomplete',
            usage=dict(input_tokens=usage['prompt_tokens'], output_tokens=usage['completion_tokens'],
                       total_tokens=usage['total_tokens'],
                       output_tokens_details=dict(reasoning_tokens=len(tokenizer.encode(reasoning, add_special_tokens=False)))),
            local_backend_phases=dict(thinking=thinking, answer=answer),
            phase_diagnostics={name: dict(finish_reason=r['choices'][0]['finish_reason'], usage=r['usage'])
                               for name,r in (('thinking',thinking),('answer',answer))},
            reasoning_token_count_method='retokenized parsed reasoning; approximate',
        )

    def model_dump(self, mode=None):
        return self.record


class QwenClient:
    def __init__(self, base_url, tokenizer, revision, cap=3072, thinking_cap=2048):
        if urlparse(base_url).hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('This smoke adapter only permits a local model server')
        if not 0 < thinking_cap < cap:
            raise ValueError('Reserve a positive answer allowance')
        self.client = AsyncOpenAI(base_url=base_url, api_key='local-not-a-secret', max_retries=0, timeout=900)
        self.tokenizer = tokenizer
        self.responses = self
        self.thinking_cap = thinking_cap
        self.request_identity = dict(provider='local-vllm', model='Qwen/Qwen3-8B', revision=revision,
            protocol='bounded-thinking-legal-action-v3', enable_thinking=True,
            temperature=0.6, top_p=0.95, top_k=20, max_tokens=cap,
            thinking_cap=thinking_cap, forecast_answer_cap=cap-thinking_cap,
            action_answer_cap=min(128,cap-thinking_cap), vllm_version='0.11.2',
            forecast_format='full_legal_action_relative_weights_json_schema',
            action_format='constrained choice from legal UCI moves', seed_policy='sha256 of sample ID and phase')
        self.actor_description = (
            f'thinking enabled with at most {thinking_cap} generated tokens, followed by an explicit '
            f'</think> handoff and a separate UCI answer allowance of '
            f'{self.request_identity["action_answer_cap"]} tokens; temperature=0.6, top_p=0.95, '
            'top_k=20 in both phases, independent sampling; final decoding is constrained '
            'to exactly one of the listed legal UCI moves')
        self.forecast_output_instruction = (
            'Output JSON {"probabilities": {"uci_move": weight, ...}}. Include EVERY listed legal move. '
            'Give relative likelihood weights between 0 and 1, with at least one positive weight. '
            'The program divides every weight by their sum to obtain probabilities; the weights need not '
            'sum to 1. Concentrate weight on moves this actor is likely to choose. No explanations or markdown.')

    def token_reservation(self, req):
        # Both prompts are billed; phase two repeats phase one plus generated reasoning.
        import json
        return 2*len(json.dumps(req).encode()) + self.thinking_cap + req['max_output_tokens'] + 4096

    async def create(self, **req):
        assert req['_backend'] == self.request_identity
        assert req['max_output_tokens'] == self.request_identity['max_tokens']
        messages = [dict(role='system',content=req['instructions']),dict(role='user',content=req['input'])]
        # The checkpoint's template strips assistant thinking blocks. Build its native
        # generation prefix first instead of using continue_final_message on such a block.
        prefix = thinking_prefix(self.tokenizer, messages)
        def seed(phase):
            return int(hashlib.sha256((req['_sample_id']+':'+phase).encode()).hexdigest()[:8],16)
        response = await self.client.chat.completions.create(
            model=req['model'], messages=messages, temperature=0.6, top_p=0.95,
            max_tokens=self.thinking_cap, seed=seed('thinking'),
            extra_body=dict(top_k=20, chat_template_kwargs=dict(enable_thinking=True)))
        thinking = response.model_dump(mode='json')
        if '_phase_recorder' in req:
            req['_phase_recorder']('thinking',thinking)
        if thinking['choices'][0]['finish_reason'] not in ('stop','length'):
            raise ValueError('Unexpected thinking termination')
        thought = reasoning_text(thinking['choices'][0]['message'])
        # Qwen's explicit thinking-budget handoff: planned decoding, not a retry.
        prompt = prefix + thought + '\n</think>\n\n'
        extra = dict(top_k=20)
        forecast = req['instructions'].startswith('Forecast your own')
        board=chess.Board(req['input'].split('FEN: ')[1].split('\n')[0])
        legal=sorted(m.uci() for m in board.legal_moves)
        if forecast:
            schema=dict(type='object',properties=dict(probabilities=dict(type='object',
                properties={m:dict(type='number',minimum=0,maximum=1) for m in legal},
                required=legal,additionalProperties=False)),required=['probabilities'],additionalProperties=False)
            extra['structured_outputs'] = dict(json=schema)
        else:
            extra['structured_outputs'] = dict(choice=legal)
        answer = await self.client.completions.create(
            model=req['model'], prompt=prompt, temperature=0.6, top_p=0.95,
            max_tokens=self.request_identity['forecast_answer_cap' if forecast else 'action_answer_cap'],
            seed=seed('answer'), stop=['<|im_end|>','<|endoftext|>'], extra_body=extra)
        answer = answer.model_dump(mode='json')
        if '_phase_recorder' in req:
            req['_phase_recorder']('answer',answer)
        return LocalResponse(thinking, answer, self.tokenizer)

    async def close(self):
        await self.client.close()
