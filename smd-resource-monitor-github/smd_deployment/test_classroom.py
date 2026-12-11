import unittest
from .classroom import current_alert, disk_trend, live_values, recent_run

def row(t, segment=0, closed=True, coverage=60):
    return {'timestamp':t,'segment':segment,'closed':closed,'coverage_seconds':coverage,'mask':[True]}

class ClassroomTests(unittest.TestCase):
    def test_window_requires_current_contiguous_closed_minutes(self):
        rows=[row(i*60) for i in range(30)]
        self.assertEqual(recent_run(rows,1800),30)
        self.assertEqual(recent_run(rows,1900),0)
        rows[20]['segment']=1
        for r in rows[21:]:r['segment']=1
        self.assertEqual(recent_run(rows,1800),10)
        rows[-1]['closed']=False
        self.assertEqual(recent_run(rows,1800),9)
    def test_missing_minute_and_coverage_do_not_bridge(self):
        rows=[row(i*60) for i in range(30)]
        rows[25]['coverage_seconds']=10
        self.assertEqual(recent_run(rows,1800),4)
    def test_cpu_and_memory_display_and_reset(self):
        prev={'timestamp':100,'boot_id':'one','aux':{'cpu_total':100,'cpu_idle':70}}
        now={'timestamp':110,'boot_id':'one','aux':{'cpu_total':200,'cpu_idle':140,'mem_available':25},'values':{'total_mem':100}}
        self.assertEqual(live_values(prev,now),{'cpu_percent':30,'memory_percent':75})
        now['boot_id']='two'
        self.assertIsNone(live_values(prev,now)['cpu_percent'])
    def test_thresholds_and_missing(self):
        metrics={'cpu_percent':81,'memory_percent':50,'load_1':1,'disk_u':2,'disk_wa':0}
        self.assertEqual(current_alert(metrics,4)['state'],'warning')
        metrics['cpu_percent']=20
        self.assertEqual(current_alert(metrics,4)['state'],'normal')
        metrics['disk_u']=None
        self.assertEqual(current_alert(metrics,4)['state'],'partial')
    def test_disk_trend_keeps_missing_gaps_and_only_closed_minutes(self):
        from .schema import NAMES
        idx=NAMES.index('disk_u')
        def sample(t, value, valid=True, closed=True, segment=0):
            values=[None]*38; mask=[False]*38
            values[idx]=value; mask[idx]=valid
            return {'timestamp':t,'values':values,'mask':mask,'closed':closed,'segment':segment}
        rows=[sample(0,12.5),sample(60,None,False),sample(120,35,segment=1),sample(180,90,closed=False)]
        points=disk_trend(rows,240)
        self.assertEqual([x['disk_percent'] for x in points],[12.5,None,35])
        self.assertEqual([x['timestamp'] for x in points],[60,120,180])
        self.assertEqual(points[-1]['segment'],1)

if __name__=='__main__':unittest.main()
