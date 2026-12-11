"""Read-only classroom dashboard over the existing local capture and CNN."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .collect import LinuxCollector, collect
from .pipeline import aggregate, make_windows, predict_normalized, validate_stats
from .schema import NAMES

PAGE = Path(__file__).with_name('classroom.html')

def live_values(previous, current):
    """Extra display-only metrics; they do not replace any model channel."""
    result = {'cpu_percent': None, 'memory_percent': None}
    values, aux = current['values'], current['aux']
    total, available = values.get('total_mem'), aux.get('mem_available')
    if isinstance(total, (float, int)) and total > 0 and isinstance(available, (float, int)) and 0 <= available <= total:
        result['memory_percent'] = 100 * (total - available) / total
    if previous and previous.get('boot_id') == current.get('boot_id'):
        if 0 < current['timestamp'] - previous['timestamp'] <= 30:
            a, b = previous.get('aux', {}), aux
            if all(isinstance(x, (int, float)) for x in (a.get('cpu_idle'), a.get('cpu_total'), b.get('cpu_idle'), b.get('cpu_total'))):
                dt, di = b['cpu_total']-a['cpu_total'], b['cpu_idle']-a['cpu_idle']
                if dt > 0 and 0 <= di <= dt:
                    result['cpu_percent'] = 100 * (dt-di)/dt
    return result

def current_alert(metrics, cpu_count):
    checks = [('cpu_percent', 80, 'CPU 使用率'), ('memory_percent', 85, '内存使用率'),
              ('load_1', 1.5*cpu_count, '系统负载'), ('disk_u', 85, '磁盘忙碌率'), ('disk_wa', 20, 'I/O 等待')]
    known = [(key, limit, label, metrics.get(key)) for key, limit, label in checks
             if isinstance(metrics.get(key), (int, float)) and math.isfinite(metrics[key])]
    hit = [f'{label} ≥ {limit:g}' for key, limit, label, value in known if value >= limit]
    return {'state': 'warning' if hit else 'normal' if len(known) == len(checks) else 'partial' if known else 'unavailable',
            'reasons': hit, 'known': len(known), 'total': len(checks),
            'thresholds': {key: limit for key, limit, label in checks}}

def recent_run(rows, now):
    """Count contiguous completed minutes ending no earlier than the last closed minute."""
    usable = [r for r in rows if r.get('closed') and r['coverage_seconds'] >= 48 and any(r['mask'])]
    if not usable or now - (usable[-1]['timestamp'] + 60) > 80:
        return 0
    count = 1
    for prev, cur in zip(reversed(usable[:-1]), reversed(usable[1:])):
        if prev['segment'] != cur['segment'] or prev['timestamp'] + 60 != cur['timestamp']:
            break
        count += 1
    return min(count, 30)

def disk_trend(rows, now):
    """Return only closed-minute disk busy percentages, preserving gaps and segments."""
    disk_index = NAMES.index('disk_u')
    return [{'timestamp': r['timestamp'] + 60,
             'disk_percent': r['values'][disk_index] if r['mask'][disk_index] else None,
             'segment': r['segment']}
            for r in rows if r.get('closed') and now - 1800 <= r['timestamp'] + 60 <= now]

class Dashboard:
    def __init__(self, args):
        self.args = args
        self.raw = Path(args.raw)
        if not self.raw.is_file(): raise ValueError('原采集文件不存在，不创建新采集文件')
        self.stats = json.loads(Path(args.stats).read_text(encoding='utf-8'))
        self.collector = LinuxCollector(args.interface, args.disk, False)
        with self.raw.open(encoding='utf-8') as f:
            first = json.loads(next(line for line in f if line.strip()))
        validate_stats(self.stats, self.collector.devices, {'machine_id_sha256': self.collector.host_id})
        validate_stats(self.stats, first['devices'], first['system'])
        from src.predict import load_checkpoint
        self.bundle = load_checkpoint(args.checkpoint, 'cpu')
        if self.bundle['window'] != 30 or self.bundle['metric_count'] != 38 or self.bundle['horizons'] != [10, 30, 50]:
            raise ValueError('模型输入契约不匹配')
        self.lock = threading.Lock()
        self.status = {'message': '正在启动采集', 'error': None, 'prediction': None}
        self.last_end = None

    def gather(self):
        try:
            collect(self.raw, self.args.interface, self.args.disk, self.args.interval, None, False, 'observation', True)
        except Exception as e:
            with self.lock: self.status.update(message='采集停止', error=str(e), prediction=None)

    def process(self):
        with self.raw.open(encoding='utf-8') as f:
            lines = f.readlines()
        records = [json.loads(line) for line in lines if line.endswith('\n') and line.strip()]
        if not records: return
        last = records[-1]
        validate_stats(self.stats, last['devices'], last['system'])
        now = time.time()
        # Only recent records participate in live windows; archived records remain intact.
        records = [r for r in records if now - 7200 <= r['timestamp'] <= now + 5]
        if not records or now - records[-1]['timestamp'] > self.args.interval * 3:
            with self.lock: self.status.update(message='采样已过期', prediction=None, error='等待新数据')
            return
        rows, quality = aggregate(records, max_gap=self.args.interval*3)
        progress = recent_run(rows, now)
        metrics = live_values(records[-2] if len(records)>1 else None, records[-1])
        metrics['load_1'] = records[-1]['values'].get('load_1')
        recent = next((r for r in reversed(rows) if r.get('closed') and r['coverage_seconds'] >= 48 and now - (r['timestamp']+60) <= 80), None)
        for name in ('disk_u','disk_wa','eth1_pi','eth1_po'):
            idx = NAMES.index(name)
            metrics[name] = recent['values'][idx] if recent and recent['mask'][idx] else None
        prediction = None
        if progress >= 30:
            windows, masks, ends = make_windows(rows, self.stats)
            if len(windows):
                from datetime import datetime
                end = datetime.fromisoformat(str(ends[-1]).replace('Z','+00:00')).timestamp()
                if 0 <= now-end <= 80:
                    prediction = {'window_end': str(ends[-1]), 'results': predict_normalized(self.bundle, windows[-1], masks[-1]),
                                  'valid_fraction': float(masks[-1].mean())}
                    if end != self.last_end:
                        with Path(self.args.predictions).open('a',encoding='utf-8') as f:
                            f.write(json.dumps(prediction,ensure_ascii=False,allow_nan=False)+'\n')
                        self.last_end = end
        history = []
        for i in range(max(0,len(records)-180),len(records)):
            sample = records[i]
            values = live_values(records[i-1] if i else None,sample)
            history.append({'timestamp':sample['timestamp'], **values})
        # Use the same closed-minute aggregation as the disk card and alert.
        disk_history = disk_trend(rows, now)
        latest = {name: records[-1]['values'].get(name) for name in NAMES}
        alert = current_alert(metrics, records[-1]['system']['cpu_logical'])
        with self.lock:
            self.status = {'message': '预测运行中' if prediction else f'采集中：连续有效分钟 {progress}/30',
                           'error': None, 'last_sample_timestamp': records[-1]['timestamp'],
                           'metrics': metrics, 'latest_raw': latest, 'alert': alert, 'history': history,
                           'disk_history': disk_history,
                           'progress': progress, 'prediction': prediction, 'quality': quality,
                           'interface': self.args.interface, 'disk': self.args.disk,
                           'sample_interval': self.args.interval, 'model': '原始 CNN fold_05',
                           'baseline': '本机短期基线（实验性）'}

    def loop(self):
        while True:
            try: self.process()
            except Exception as e:
                with self.lock: self.status.update(message='处理出错',error=str(e),prediction=None)
                print(traceback.format_exc(),flush=True)
            time.sleep(5)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--stats',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--interface',required=True);p.add_argument('--disk',required=True)
    p.add_argument('--interval',type=float,default=10);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765)
    a=p.parse_args()
    if not 0 < a.interval <= 60: p.error('采样间隔无效')
    lock_path=Path(a.raw+'.classroom.lock');lock=lock_path.open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('该采集文件已有课堂程序运行')
    app=Dashboard(a)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/api/status':
                with app.lock: state=dict(app.status)
                if time.time()-state.get('last_sample_timestamp',0)>a.interval*3:
                    state.update(message='采样不可用或已过期',prediction=None,alert={'state':'unavailable','reasons':[]},metrics={},history=[],disk_history=[])
                data=json.dumps(state,ensure_ascii=False,allow_nan=False).encode();typ='application/json; charset=utf-8'
            elif path=='/':data=PAGE.read_bytes();typ='text/html; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    server=ThreadingHTTPServer((a.host,a.port),Handler)
    threading.Thread(target=app.gather,daemon=True).start();threading.Thread(target=app.loop,daemon=True).start()
    print(f'课堂页面 http://127.0.0.1:{a.port}，追加采集：{a.raw}',flush=True)
    server.serve_forever()

if __name__=='__main__':main()
