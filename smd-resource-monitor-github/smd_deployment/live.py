"""Exploratory live monitor: Linux -> provisional target baseline -> CNN -> proxy follow-up."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import traceback
from urllib.parse import urlparse
import numpy as np

from .collect import collect
from .pipeline import aggregate,fit_baseline,make_windows,predict_normalized,write_canonical,NORMALIZER_VERSION
from .schema import NAMES,VERSION

HTML = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SMD38 实时预测实验</title><style>body{font:16px system-ui;background:#0b1728;color:#e7f1fd;max-width:1050px;margin:40px auto;padding:0 20px}article{background:#152b42;border-radius:12px;padding:20px;margin:14px 0}h1{margin-bottom:8px}p{color:#b2c9dc;line-height:1.6}.warn{background:#514525}.grid{display:flex;gap:12px;flex-wrap:wrap}.card{background:#1f3c55;padding:16px;border-radius:10px;flex:1;min-width:160px}.card strong{display:block;font-size:22px;margin:10px 0;color:#77ddcc}.card strong.alert{color:#ffc676}small{color:#aabfd1}pre{white-space:pre-wrap}</style><h1>虚拟机资源预测实验</h1><p>实时采集 → 分钟聚合 → 目标机短时基线 → CNN → 后续观测</p><article class="warn">实验性结果：使用短时基线，未满足完整工作日基线要求。部分字段缺失，模型训练分布来自 SMD；阈值状态仅是观测代理，不能作为故障真值或可靠性证明。</article><article><h2>采集与准备状态</h2><p id="progress">加载中…</p></article><article><h2>未来区间异常预测</h2><div id="predictions" class="grid">等待数据…</div><p id="current"></p></article><article><h2>后续观测对照</h2><p>与未来区间中的资源阈值状态比较，仅用于演示，不代表已验证的实际故障。</p><pre id="evaluation"></pre></article><script>const e=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));async function update(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();document.getElementById('progress').textContent=d.message+'；已采集 '+d.samples+' 条，分钟桶 '+d.buckets+' 个；基线分钟 '+d.baseline_minutes+'/30';document.getElementById('current').textContent='当前阈值代理状态：'+(d.current_proxy||'等待')+'；可用通道 '+(d.valid_channels??'—')+'/38；采样错误：'+(d.error||'无');let el=document.getElementById('predictions');el.innerHTML=d.latest_prediction?d.latest_prediction.results.map(r=>`<div class="card">未来 ${r.horizon} 分钟<strong class="${r.alert?'alert':''}">${r.alert?'预测异常':'未预测异常'}</strong><small>分数 ${(100*r.probability).toFixed(2)}% · 阈值 ${(100*r.threshold).toFixed(1)}%</small></div>`).join(''):'等待完成热身和短时基线';document.getElementById('evaluation').textContent=JSON.stringify(d.evaluation,null,2)}catch(e){document.getElementById('progress').textContent='服务连接中断'}}update();setInterval(update,5000)</script></html>'''

def proxy_for(row,cpu_count):
    """Observable threshold proxy, not an independently verified fault label."""
    checks=[]; reasons=[]
    for name,limit,label in [('load_1',1.5*cpu_count,'load_1'),('disk_u',85.,'disk_u'),('disk_wa',20.,'disk_wa')]:
        i=NAMES.index(name)
        if row['mask'][i]:
            hit=row['values'][i]>=limit;checks.append(hit)
            if hit:reasons.append(label)
    return {'timestamp':row['timestamp'],'anomaly':True if reasons else False if len(checks)==3 else None,'reasons':reasons}

def evaluate(predictions, observations):
    results={}
    for horizon in (10,30,50):
        tp=fp=tn=fn=pending=unknown=0
        for prediction in predictions:
            start=prediction['window_end_epoch']; intervals=[observations.get(start+i*60) for i in range(horizon)]
            if any(x is None for x in intervals):
                if observations and max(observations)+60>=start+horizon*60:unknown+=1
                else:pending+=1
                continue
            flags=[x['anomaly'] for x in intervals]
            if True in flags: actual=True
            elif all(x is False for x in flags):actual=False
            else:unknown+=1;continue
            predicted=next(x['alert'] for x in prediction['results'] if x['horizon']==horizon)
            if predicted and actual:tp+=1
            elif predicted:fp+=1
            elif actual:fn+=1
            else:tn+=1
        total=tp+fp+tn+fn
        results[str(horizon)]={'resolved':total,'pending':pending,'unknown':unknown,'TP':tp,'FP':fp,'TN':tn,'FN':fn,
                               'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
    return results

class Experiment:
    def __init__(self,args):
        self.args=args;self.out=Path(args.out)
        if getattr(args,'resume',False):
            if not (self.out/'raw_samples.jsonl').is_file() or (self.out/'predictions.jsonl').exists():raise ValueError('只能恢复尚未产生预测的现有实验')
            old=self.out/'proxy_observations.jsonl';archive=self.out/'proxy_observations_before_resume.jsonl'
            if old.exists():
                if archive.exists():raise ValueError('恢复前观测记录归档已存在，未覆盖')
                old.rename(archive)
        else:self.out.mkdir(parents=True,exist_ok=False)
        self.raw=self.out/'raw_samples.jsonl';self.lock=threading.Lock();self.stop=threading.Event()
        self.predictions=[];self.observations={};self.seen=set();self.baseline=None
        self.status={'message':'正在启动采集','samples':0,'buckets':0,'baseline_minutes':0,'error':None,
                     'current_proxy':None,'latest_prediction':None,'valid_channels':None,'evaluation':{}}
        from src.predict import load_checkpoint
        self.bundle=load_checkpoint(args.checkpoint,'cpu')
        if self.bundle['window']!=30 or self.bundle['metric_count']!=38 or self.bundle['horizons']!=[10,30,50]:raise ValueError('模型契约不兼容')

    def record(self,name,data):
        with (self.out/name).open('a',encoding='utf-8') as f:f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')

    def gather(self):
        try: collect(self.raw,self.args.interface,self.args.disk,self.args.interval,None,False,'baseline',getattr(self.args,'resume',False))
        except Exception as e:
            with self.lock:self.status['error']='采集停止：'+str(e)
            self.stop.set()

    def process(self):
        try:
            if not self.raw.exists():return
            text=self.raw.read_text(encoding='utf-8')
            if text and not text.endswith('\n'):text=text.rsplit('\n',1)[0] if '\n' in text else ''
            records=[json.loads(line) for line in text.splitlines() if line.strip()]
            if not records:return
            if any(r['devices']!=records[0]['devices'] or r['system']!=records[0]['system'] for r in records):raise ValueError('设备或主机信息发生变化，停止预测')
            rows,quality=aggregate(records,max_gap=self.args.interval*3)
            complete=[r for r in rows if r['closed'] and r['coverage_seconds']>=48 and any(r['mask'])]
            for r in complete:
                if r['timestamp'] in self.observations:continue
                proxy=proxy_for(r,records[0]['system']['cpu_logical']);self.observations[r['timestamp']]=proxy;self.record('proxy_observations.jsonl',proxy)
            # First five minutes are excluded as warm-up; requires 30 distinct covered minute buckets.
            warmup_start=records[0]['timestamp']+300
            eligible=[r for r in complete if r['timestamp']>=warmup_start]
            if self.baseline is None and len({r['timestamp'] for r in eligible})>=30:
                # Train on the first 30 covered minutes only, then keep parameters frozen.
                base=eligible[:30]
                self.baseline=fit_baseline(base,records[0]['devices'],minimum_minutes=30,system=records[0]['system'])
                self.baseline['baseline_kind']='provisional_30_minutes_not_full_workday'
                self.baseline['caution']='仅用于实验；未满足工作日基线要求，未验证目标机是否健康'
                (self.out/'baseline_stats_provisional.json').write_text(json.dumps(self.baseline,ensure_ascii=False,indent=2),encoding='utf-8')
            latest=None
            if self.baseline:
                windows,masks,ends=make_windows(rows,self.baseline)
                if len(windows):
                    end=int(datetime.fromisoformat(str(ends[-1]).replace('Z','+00:00')).timestamp())
                    if end not in self.seen:
                        result=predict_normalized(self.bundle,windows[-1],masks[-1])
                        latest={'window_end':str(ends[-1]),'window_end_epoch':end,'results':result,
                                'mask_valid_fraction':float(masks[-1].mean()),'source':'目标虚拟机实时采集',
                                'baseline_kind':'provisional_30_minutes_not_full_workday'}
                        tmp=self.out/'model_input.npz.tmp'
                        with tmp.open('wb') as f:np.savez_compressed(f,windows=windows[-1:],masks=masks[-1:],
                            window_end_timestamps=ends[-1:],schema_version=VERSION,normalizer_version=NORMALIZER_VERSION)
                        tmp.replace(self.out/'model_input.npz')
                        self.predictions.append(latest);self.seen.add(end);self.record('predictions.jsonl',latest)
            write_canonical(rows,quality,self.out/'canonical')
            evaluation=evaluate(self.predictions,self.observations)
            with self.lock:
                self.status.update(samples=len(records),buckets=len(complete),baseline_minutes=min(len({r['timestamp'] for r in eligible}),30),
                    last_sample_timestamp=records[-1]['timestamp'],error=None,
                    message='实验预测运行中' if self.baseline else '采集中：先预热 5 分钟，再积累 30 个有效分钟作为临时基线',
                    current_proxy=('异常 '+','.join(self.observations[complete[-1]['timestamp']]['reasons']) if self.observations[complete[-1]['timestamp']]['anomaly'] else '正常' if self.observations[complete[-1]['timestamp']]['anomaly'] is False else '不可用') if complete else None,
                    valid_channels=sum(complete[-1]['mask']) if complete else None,evaluation=evaluation)
                if latest:self.status['latest_prediction']=latest
                snapshot=dict(self.status)
            tmp=self.out/'status.json.tmp';tmp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(self.out/'status.json')
        except Exception as e:
            with self.lock:self.status['error']=str(e);self.status['message']='处理出错；请查看实验日志'
            print(traceback.format_exc(),flush=True)

    def loop(self):
        while not self.stop.is_set():
            self.process();self.stop.wait(10)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--interface',required=True);p.add_argument('--disk',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--interval',type=float,default=10);p.add_argument('--port',type=int,default=8765);p.add_argument('--resume',action='store_true')
    args=p.parse_args();app=Experiment(args)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/api/status':
                with app.lock:
                    current=dict(app.status)
                    latest=current.get('last_sample_timestamp')
                    if latest is not None and time.time()-latest>args.interval*3:
                        current['message']='采样已过期；预测暂不可用';current['latest_prediction']=None
                    content=json.dumps(current,ensure_ascii=False,allow_nan=False).encode()
                kind='application/json; charset=utf-8'
            elif path=='/':content=HTML.encode();kind='text/html; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
    server=ThreadingHTTPServer(('0.0.0.0',args.port),Handler)
    threading.Thread(target=app.gather,daemon=True).start();threading.Thread(target=app.loop,daemon=True).start()
    print(f'实验运行中： http://127.0.0.1:{args.port} 数据目录：{app.out}',flush=True)
    server.serve_forever()

if __name__=='__main__':main()
