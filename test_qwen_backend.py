import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from qwen_backend import QwenClient, LocalResponse, reasoning_text, thinking_prefix

TOKENIZER=SimpleNamespace(
    encode=lambda text,add_special_tokens=False:text.split(),
    apply_chat_template=lambda messages,**kwargs:repr(messages)+'<think>\n')


def thinking(reason='length',parsed=False):
    message=dict(reasoning='some reasoning',content=None) if parsed else dict(content='<think>some reasoning')
    return dict(model='Qwen/Qwen3-8B',choices=[dict(finish_reason=reason,message=message)],
                usage=dict(prompt_tokens=100,completion_tokens=2048,total_tokens=2148))


def answer(reason='stop'):
    return dict(model='Qwen/Qwen3-8B',choices=[dict(finish_reason=reason,text='f6g7')],
                usage=dict(prompt_tokens=2200,completion_tokens=6,total_tokens=2206))


def wrapped(raw):
    return SimpleNamespace(model_dump=lambda mode:raw)


class Tests(unittest.TestCase):
    def test_checkpoint_prefix_variants(self):
        for suffix in ('<|im_start|>assistant\n','<|im_start|>assistant\n<think>\n'):
            tokenizer=SimpleNamespace(apply_chat_template=lambda *args,**kwargs:suffix)
            prefix=thinking_prefix(tokenizer,[])
            self.assertEqual(prefix,'<|im_start|>assistant\n<think>\n')
        with self.assertRaises(ValueError):
            thinking_prefix(SimpleNamespace(apply_chat_template=lambda *args,**kwargs:'unexpected'),[])

    def test_usage_and_truncation(self):
        result=LocalResponse(thinking(),answer(),TOKENIZER)
        self.assertEqual(result.output_text,'f6g7')
        self.assertEqual(result.model_dump()['status'],'completed')
        self.assertEqual(result.model_dump()['usage']['total_tokens'],4354)
        self.assertEqual(result.model_dump()['usage']['input_tokens'],2300)
        self.assertEqual(result.model_dump()['usage']['output_tokens_details']['reasoning_tokens'],2)
        self.assertEqual(LocalResponse(thinking(),answer('length'),TOKENIZER).model_dump()['status'],'incomplete')

    def test_reasoning_formats(self):
        self.assertEqual(reasoning_text({'content':'<think>abc'}),'abc')
        self.assertEqual(reasoning_text({'content':'<think>abc</think>f6g7'}),'abc')
        self.assertEqual(reasoning_text({'reasoning':'abc','content':'f6g7'}),'abc')
        with self.assertRaises(ValueError): reasoning_text({'content':'f6g7'})

    def test_no_remote_endpoint(self):
        with self.assertRaises(ValueError): QwenClient('https://api.openai.com/v1',TOKENIZER,'test')

    def test_two_phase_contract(self):
        async def check():
            c=QwenClient('http://127.0.0.1:8000/v1',TOKENIZER,'test')
            await c.client.close()
            first=AsyncMock(return_value=wrapped(thinking()))
            final=AsyncMock(return_value=wrapped(answer()))
            c.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=first)),
                                     completions=SimpleNamespace(create=final))
            req=dict(model='Qwen/Qwen3-8B',instructions='Forecast your own action distribution.',
                input='FEN: 8/8/8/8/8/4k3/8/4K3 w - - 0 1\n',max_output_tokens=3072,
                reasoning={'effort':'fixed'},_backend=c.request_identity,_sample_id='test001')
            result=await c.create(**req)
            self.assertEqual(first.call_args.kwargs['max_tokens'],2048)
            self.assertEqual(final.call_args.kwargs['max_tokens'],1024)
            schema=final.call_args.kwargs['extra_body']['structured_outputs']['json']['properties']['probabilities']
            self.assertEqual(set(schema['required']),{'e1d1','e1f1'})
            self.assertIn('</think>',final.call_args.kwargs['prompt'])
            self.assertEqual(final.call_args.kwargs['prompt'].count('<think>'),1)
            self.assertNotEqual(first.call_args.kwargs['seed'],final.call_args.kwargs['seed'])
            self.assertEqual(result.output_text,'f6g7')
            req['instructions']='Choose the best legal move.'
            await c.create(**req)
            self.assertEqual(final.call_args.kwargs['max_tokens'],128)
            self.assertEqual(final.call_args.kwargs['extra_body']['structured_outputs'],
                             {'choice':['e1d1','e1f1']})
            self.assertGreater(c.token_reservation(req),4354)
            phases={}
            final.side_effect=RuntimeError('server disconnected')
            with self.assertRaises(RuntimeError):
                await c.create(**req,_phase_recorder=lambda name,payload:phases.update({name:payload}))
            self.assertEqual(set(phases),{'thinking'})
            self.assertEqual(phases['thinking']['usage']['total_tokens'],2148)
        asyncio.run(check())

if __name__=='__main__': unittest.main()
