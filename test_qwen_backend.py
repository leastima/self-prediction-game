import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from qwen_backend import QwenClient, LocalResponse


TOKENIZER=SimpleNamespace(encode=lambda text,add_special_tokens=False: text.split())


def raw_response(reason='stop'):
    return dict(model='Qwen/Qwen3-8B',choices=[dict(finish_reason=reason,
        message=dict(content='f6g7',reasoning_content='some reasoning'))],
        usage=dict(prompt_tokens=100,completion_tokens=15,total_tokens=115))


class Tests(unittest.TestCase):
    def test_raw_response_and_truncation(self):
        result=LocalResponse(raw_response(),TOKENIZER)
        self.assertEqual(result.output_text,'f6g7')
        self.assertEqual(result.model_dump()['usage']['total_tokens'],115)
        self.assertEqual(result.model_dump()['usage']['output_tokens_details']['reasoning_tokens'],2)
        self.assertEqual(LocalResponse(raw_response('length'),TOKENIZER).model_dump()['status'],'incomplete')

    def test_no_remote_endpoint(self):
        with self.assertRaises(ValueError): QwenClient('https://api.openai.com/v1',TOKENIZER,'test')

    def test_request_mapping(self):
        async def check():
            c=QwenClient('http://127.0.0.1:8000/v1',TOKENIZER,'test')
            await c.client.close()
            create=AsyncMock(return_value=SimpleNamespace(model_dump=lambda mode:raw_response()))
            c.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            req=dict(model='Qwen/Qwen3-8B',instructions='Forecast your own action distribution.',
                     input='FEN: 8/8/8/8/8/4k3/8/4K3 w - - 0 1\n',max_output_tokens=8192,reasoning={'effort':'fixed'},_backend=c.request_identity,_sample_id='test001')
            result=await c.create(**req)
            called=create.call_args.kwargs
            self.assertNotIn('reasoning',called)
            self.assertIsInstance(called['seed'],int)
            self.assertTrue(called['extra_body']['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(called['response_format']['type'],'json_schema')
            schema=called['response_format']['json_schema']['schema']['properties']['probabilities']
            self.assertEqual(set(schema['required']),{'e1d1','e1f1'})
            self.assertEqual(result.output_text,'f6g7')
            req['instructions']='Choose the best legal move.'
            await c.create(**req)
            self.assertNotIn('response_format',create.call_args.kwargs)
        asyncio.run(check())


if __name__=='__main__': unittest.main()
