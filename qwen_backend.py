"""Local vLLM backend. No remote paid API or API key is used."""
from urllib.parse import urlparse
from openai import AsyncOpenAI
import chess
import hashlib


class LocalResponse:
    def __init__(self, raw, tokenizer):
        self.raw = raw
        choice = raw['choices'][0]
        message = choice['message']
        self.output_text = message.get('content') or ''
        reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
        usage = raw['usage']
        self.record = dict(
            model=raw['model'],
            status='completed' if choice['finish_reason'] == 'stop' else 'incomplete',
            usage=dict(input_tokens=usage['prompt_tokens'], output_tokens=usage['completion_tokens'],
                       total_tokens=usage['total_tokens'],
                       output_tokens_details=dict(reasoning_tokens=len(tokenizer.encode(reasoning, add_special_tokens=False)))),
            local_backend_response=raw,
            reasoning_token_count_method='retokenized parsed reasoning; approximate',
        )

    def model_dump(self, mode=None):
        return self.record


class QwenClient:
    def __init__(self, base_url, tokenizer, revision, cap=8192):
        if urlparse(base_url).hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('This smoke adapter only permits a local model server')
        self.client = AsyncOpenAI(base_url=base_url, api_key='local-not-a-secret', max_retries=0, timeout=900)
        self.tokenizer = tokenizer
        self.responses = self
        self.request_identity = dict(provider='local-vllm', model='Qwen/Qwen3-8B', revision=revision,
                                     enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20,
                                     max_tokens=cap, vllm_version='0.11.2', forecast_format='full_legal_action_json_schema',
                                     action_format='unconstrained text', seed_policy='sha256 of independent sample ID')
        self.actor_description = (f'thinking enabled, temperature=0.6, top_p=0.95, top_k=20, '
                                  f'max_tokens={cap} including reasoning and final answer, independent sampling')

    async def create(self, **req):
        assert req['_backend'] == self.request_identity
        assert req['max_output_tokens'] == self.request_identity['max_tokens']
        kwargs = dict(model=req['model'],
                      messages=[dict(role='system', content=req['instructions']), dict(role='user', content=req['input'])],
                      temperature=0.6, top_p=0.95, max_tokens=req['max_output_tokens'],
                      extra_body=dict(top_k=20, chat_template_kwargs=dict(enable_thinking=True)))
        kwargs['seed']=int(hashlib.sha256(req['_sample_id'].encode()).hexdigest()[:8],16)
        if req['instructions'].startswith('Forecast your own'):
            board=chess.Board(req['input'].split('FEN: ')[1].split('\n')[0])
            legal=sorted(m.uci() for m in board.legal_moves)
            schema=dict(type='object',properties=dict(probabilities=dict(type='object',
                properties={m:dict(type='number',minimum=0,maximum=1) for m in legal},
                required=legal,additionalProperties=False)),required=['probabilities'],additionalProperties=False)
            kwargs['response_format'] = dict(type='json_schema',json_schema=dict(name='action_distribution',strict=True,schema=schema))
        response = await self.client.chat.completions.create(**kwargs)
        return LocalResponse(response.model_dump(mode='json'), self.tokenizer)

    async def close(self):
        await self.client.close()
