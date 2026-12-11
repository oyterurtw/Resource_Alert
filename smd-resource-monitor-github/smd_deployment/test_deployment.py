import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from .schema import SCHEMA,NAMES,VERSION
from .pipeline import aggregate,write_canonical,load_canonical,fit_baseline,make_windows,validate_stats,predict_normalized

DEV={'interface':'eth0','disk':'sda','disk_scope':'single_whole_block_device'}
def sample(t, counter=None, boot='boot', mono=None):
    v={x.name:10. for x in SCHEMA};v['disk_u']=0 if counter is None else counter
    for x in SCHEMA:
        if x.source_type=='counter':v[x.name]=t if counter is None else counter
    return {'timestamp':float(t),'monotonic':float(t if mono is None else mono),'boot_id':boot,
            'values':v,'aux':{'disk_ops':t+1,'disk_time_ms':2*(t+1),'cpu_iowait':t,'cpu_total':10*t},'devices':DEV,'schema_version':VERSION}
def sequence(n=181, interval=10):return [sample(i*interval) for i in range(n)]

class DeploymentTests(unittest.TestCase):
    def test_schema_headers_and_mask_roundtrip(self):
        rows,q=aggregate(sequence(20))
        with tempfile.TemporaryDirectory() as d:
            write_canonical(rows,q,d)
            for name in ('canonical_1min.csv','canonical_1min_mask.csv'):
                with open(Path(d)/name,encoding='utf-8') as f:self.assertEqual(next(csv.reader(f)),NAMES)
            self.assertEqual(load_canonical(d)[0]['mask'],rows[0]['mask'])
    def test_duplicate(self):
        a=sequence(8);a.insert(4,dict(a[3]));rows,q=aggregate(a);self.assertEqual(q['duplicates'],1)
    def test_backward_clock_segments(self):
        rows,q=aggregate([sample(60),sample(70),sample(20,mono=80),sample(30,mono=90)])
        self.assertEqual(q['clock_backwards'],1);self.assertEqual(len({x['segment'] for x in rows}),2)
    def test_boundary_and_rate(self):
        rows,q=aggregate(sequence(13));self.assertEqual([x['timestamp'] for x in rows],[0,60,120])
        idx=NAMES.index('active_opens');self.assertEqual(rows[0]['values'][idx],1);self.assertTrue(rows[0]['mask'][idx])
        self.assertTrue(rows[0]['closed']);self.assertFalse(rows[-1]['closed'])
    def test_not_use_open_bucket_in_window(self):
        records=sequence(180)
        rows,_=aggregate(records)
        stats=fit_baseline(rows,DEV,minimum_minutes=1)
        windows,_,_=make_windows(rows,stats)
        self.assertEqual(len(windows),0)
    def test_resets_not_negative(self):
        records=sequence(7);records[3]['values']['active_opens']=0
        rows,q=aggregate(records);i=NAMES.index('active_opens');self.assertFalse(rows[0]['mask'][i]);self.assertIsNone(rows[0]['values'][i])
    def test_counter_rollover(self):
        records=sequence(7);records[3]['values']['udp_in_dg']=1;rows,_=aggregate(records)
        self.assertFalse(rows[0]['mask'][NAMES.index('udp_in_dg')])
    def test_missing_mask(self):
        records=sequence(7);records[2]['values']['load_1']=None;rows,_=aggregate(records)
        self.assertFalse(rows[0]['mask'][NAMES.index('load_1')])
    def test_std_constant_and_stats_reload(self):
        rows,_=aggregate(sequence(20));stats=fit_baseline(rows,DEV,minimum_minutes=1)
        self.assertEqual(stats['std'][NAMES.index('load_1')],1)
        self.assertEqual(validate_stats(json.loads(json.dumps(stats)),DEV)['columns'],NAMES)
        with self.assertRaises(ValueError):validate_stats(stats,{'interface':'other'})
    def test_gap_never_crossed(self):
        records=sequence(181)+[sample(2000+i*10,mono=2000+i*10) for i in range(180)]
        rows,q=aggregate(records);stats=fit_baseline(rows,DEV,minimum_minutes=1);w,m,t=make_windows(rows,stats)
        self.assertGreater(q['large_gaps'],0)
        for i in range(29,len(rows)):
            group=rows[i-29:i+1]
            if group[0]['segment']!=group[-1]['segment']:
                self.assertTrue(any(group[j]['timestamp']!=group[0]['timestamp']+j*60 or group[j]['segment']!=group[0]['segment'] for j in range(30)))
        self.assertLessEqual(len(w),2)
    def test_window_shape_normalization_separation(self):
        rows,_=aggregate(sequence(187));stats=fit_baseline(rows,DEV,minimum_minutes=1)
        windows,masks,ends=make_windows(rows,stats)
        self.assertGreater(len(windows),0);self.assertEqual(windows.shape[1:],(30,38));self.assertEqual(masks.shape,windows.shape)
        self.assertEqual(windows[0,0,NAMES.index('load_1')],0);self.assertEqual(rows[0]['values'][NAMES.index('load_1')],10)
        self.assertEqual(len(ends),len(windows))
    def test_24h_enforced(self):
        rows,_=aggregate(sequence(200))
        with self.assertRaisesRegex(ValueError,'基线不足'):fit_baseline(rows,DEV)
    def test_boot_change(self):
        records=sequence(20);records[8]['boot_id']='new'
        rows,q=aggregate(records);self.assertGreaterEqual(q['reboots'],1)
    def test_weighted_service_time(self):
        rows,_=aggregate(sequence(7));i=NAMES.index('disk_svc');self.assertAlmostEqual(rows[0]['values'][i],2)
    def test_unreadable_counter_invalid(self):
        records=sequence(8);records[3]['values']['in_errs']=None;rows,_=aggregate(records)
        self.assertFalse(rows[0]['mask'][NAMES.index('in_errs')])
    def test_invalid_percent(self):
        records=sequence(7)
        for n,r in enumerate(records):r['values']['disk_u']=n*100000
        rows,_=aggregate(records);self.assertFalse(rows[0]['mask'][NAMES.index('disk_u')])
    def test_model_path_matches_predict_window(self):
        from src.model import build_model
        from .pipeline import predict_raw_with_target_stats
        rows,_=aggregate(sequence(187));stats=fit_baseline(rows,DEV,minimum_minutes=1)
        windows,masks,_=make_windows(rows,stats)
        group=rows[:30]
        raw=np.array([[v if v is not None else np.nan for v in r['values']] for r in group])
        mask=np.array([r['mask'] for r in group])
        model=build_model(38,3,.2);model.eval()
        bundle={'model':model,'window':30,'metric_count':38,'horizons':[10,30,50],'thresholds':np.array([.2,.3,.4])}
        a=predict_raw_with_target_stats(bundle,raw,mask,stats)
        b=predict_normalized(bundle,windows[0],masks[0])
        for left,right in zip(a,b):self.assertAlmostEqual(left['probability'],right['probability'],places=6)

if __name__=='__main__':unittest.main()
