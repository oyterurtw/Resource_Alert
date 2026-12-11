import unittest
from .live import evaluate,proxy_for
from .schema import NAMES

class LiveTests(unittest.TestCase):
    def test_proxy_missing_is_unknown(self):
        row={'timestamp':0,'values':[None]*38,'mask':[False]*38}
        self.assertIsNone(proxy_for(row,4)['anomaly'])
        i=NAMES.index('disk_u');row['values'][i]=99;row['mask'][i]=True
        self.assertIs(proxy_for(row,4)['anomaly'],True)
    def test_future_interval_boundaries(self):
        pred={'window_end_epoch':600,'results':[{'horizon':h,'alert':h==10} for h in (10,30,50)]}
        obs={600+i*60:{'anomaly':False} for i in range(50)}
        obs[600+9*60]['anomaly']=True
        result=evaluate([pred],obs)
        self.assertEqual(result['10']['TP'],1)
        self.assertEqual(result['30']['FN'],1)
        self.assertEqual(result['50']['FN'],1)
        del obs[600]
        self.assertEqual(evaluate([pred],obs)['10']['unknown'],1)
    def test_unknown_not_normal(self):
        pred={'window_end_epoch':0,'results':[{'horizon':h,'alert':False} for h in (10,30,50)]}
        obs={i*60:{'anomaly':False} for i in range(10)};obs[120]['anomaly']=None
        self.assertEqual(evaluate([pred],obs)['10']['unknown'],1)

if __name__=='__main__':unittest.main()
