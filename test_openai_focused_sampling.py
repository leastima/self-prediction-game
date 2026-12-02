import json
from pathlib import Path
import tempfile
import unittest
from one_shot_tree import save
from openai_focused_sampling import summarize,import_samples


class FocusedTests(unittest.TestCase):
    def test_stable_behavior_can_have_maximal_forecast_error(self):
        history=[]
        for n in [10,20,40]:history.append(summarize(['a']*n,[{'a':0.,'b':1.}]*3,history))
        self.assertFalse(history[0]['practically_stable'])
        self.assertFalse(history[1]['practically_stable'])
        self.assertTrue(history[2]['practically_stable'])
        self.assertEqual(history[2]['tv_to_forecasts'],[1.,1.,1.])
        self.assertGreater(history[2]['marginal_wilson95']['b'][1],0)

    def test_diffuse_distribution_requires_more_samples(self):
        history=[]
        for n in [10,20,40,80,100]:
            history.append(summarize(['a','b']*(n//2),[{'a':.5,'b':.5}]*3,history))
        self.assertFalse(history[2]['practically_stable'])
        self.assertFalse(history[3]['practically_stable'])
        self.assertTrue(history[4]['practically_stable'])

    def test_drift_is_not_stability(self):
        history=[]
        for n in [10,20]:history.append(summarize(['a']*n,[{'a':1.,'b':0.}]*3,history))
        result=summarize(['a']*20+['b']*20,[{'a':1.,'b':0.}]*3,history)
        self.assertFalse(result['practically_stable'])
        self.assertEqual(result['disjoint_half_tv'],1)

    def test_cache_requires_exact_request_match(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';out=Path(temp)/'out'
            folder=source/'samples'/'medium'/'g4f3'/'001'
            save(folder/'request.json',{'effort':'high'})
            save(folder/'summary.json',{'status':'completed','valid':True,'move':'a'})
            with self.assertRaises(ValueError):import_samples(source,out,'g4f3',{'effort':'medium'})
            rows=import_samples(source,out,'g4f3',{'effort':'high'})
            self.assertEqual(len(rows),1)
            self.assertTrue(json.loads((out/'samples'/'medium'/'g4f3'/'001'/'summary.json').read_text())['reused'])


if __name__=='__main__':unittest.main()
