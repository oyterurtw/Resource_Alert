"""Minute buckets, masked baseline statistics and 30-minute model windows."""
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np
from .schema import SCHEMA, NAMES, VERSION

NORMALIZER_VERSION='target-baseline-zscore-1.0'

def finite(x, maximum=None):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and x>=0 and (maximum is None or x<=maximum)

def timestamp(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat().replace('+00:00','Z')

def aggregate(records, max_gap=30.0, min_coverage=0.8):
    """Preserve acquisition order; duplicates dropped and backward jumps start a segment.

    Counter intervals are split proportionally at UTC minute boundaries. Gaps,
    resets and missing values invalidate affected channel buckets, not zero-fill.
    """
    bins={};prev=None;segment=0;last_by_segment={};quality={'duplicates':0,'clock_backwards':0,'large_gaps':0,'reboots':0,'errors':{}}
    def get(seg, bucket):
        key=(seg,int(bucket))
        if key not in bins:
            bins[key]={'time':int(bucket),'segment':seg,'coverage':0.0,'gauge':{},'integral':{},'weight':{},'last':{},'bad':{}}
        return bins[key]
    def bad(bin_,name,reason):
        bin_['bad'].setdefault(name,set()).add(reason)
    def issue(reason):quality['errors'][reason]=quality['errors'].get(reason,0)+1
    for rec in records:
        t=rec.get('timestamp');mono=rec.get('monotonic');boot=rec.get('boot_id')
        if not finite(t): issue('invalid_timestamp');prev=None;segment+=1;continue
        if prev:
            dt=t-prev['timestamp']
            if dt==0:quality['duplicates']+=1;continue
            if dt<0:quality['clock_backwards']+=1;segment+=1;prev=None
            elif boot is None or prev.get('boot_id') is None or boot!=prev.get('boot_id'):
                quality['reboots']+=1;segment+=1;prev=None
            elif not finite(mono) or not finite(prev.get('monotonic')) or mono<=prev['monotonic']:
                quality['clock_backwards']+=1;segment+=1;prev=None
            elif dt>max_gap or abs(dt-(mono-prev['monotonic']))>max(2.,dt*.2):
                quality['large_gaps']+=1;segment+=1;prev=None
        bucket=math.floor(t/60)*60; b=get(segment,bucket)
        vals=rec.get('values',{})
        for field in SCHEMA:
            if field.source_type!='gauge':continue
            x=vals.get(field.name)
            if finite(x,field.maximum):
                b['gauge'].setdefault(field.name,[]).append(x);b['last'][field.name]=x
            else:bad(b,field.name,'missing_or_invalid')
        if prev:
            old=prev.get('values',{});aux=rec.get('aux',{});old_aux=prev.get('aux',{});dt=t-prev['timestamp']
            rates={}; invalid={}
            for field in SCHEMA:
                if field.source_type!='counter':continue
                name=field.name
                if field.aggregate in ('io_weighted','cpu_ratio'):
                    a,c=('disk_time_ms','disk_ops') if field.aggregate=='io_weighted' else ('cpu_iowait','cpu_total')
                    x,y=aux.get(a),aux.get(c);px,py=old_aux.get(a),old_aux.get(c)
                    if not all(finite(z) for z in (x,y,px,py)) or x<px or y<py:
                        invalid[name]='missing_or_counter_reset';continue
                    numerator,denominator=x-px,y-py
                    if denominator==0:
                        invalid[name]='no_operations_or_cpu_ticks';continue
                    result=numerator/denominator*(100 if field.aggregate=='cpu_ratio' else 1)
                    if not finite(result,field.maximum):invalid[name]='invalid_ratio';continue
                    rates[name]=(numerator,denominator)
                else:
                    x,px=vals.get(name),old.get(name)
                    if not finite(x) or not finite(px) or x<px:
                        invalid[name]='missing_or_counter_reset';continue
                    rate=(x-px)/dt*(.1 if field.aggregate=='busy_ratio' else 1.)
                    if not finite(rate,field.maximum):invalid[name]='invalid_rate';continue
                    rates[name]=rate
            pos=prev['timestamp']
            while pos<t:
                start=math.floor(pos/60)*60;end=min(t,start+60);overlap=end-pos
                if overlap<=0:break
                dest=get(segment,start);dest['coverage']+=overlap
                for name,why in invalid.items():bad(dest,name,why)
                for field in SCHEMA:
                    name=field.name
                    if name not in rates:continue
                    if field.aggregate in ('io_weighted','cpu_ratio'):
                        numerator,denominator=rates[name];dest['integral'][name]=dest['integral'].get(name,0)+numerator*overlap/dt
                        dest['weight'][name]=dest['weight'].get(name,0)+denominator*overlap/dt
                    else:
                        dest['integral'][name]=dest['integral'].get(name,0)+rates[name]*overlap
                        dest['weight'][name]=dest['weight'].get(name,0)+overlap
                pos=end
        last_by_segment[segment]=t
        prev=rec
    rows=[]
    for (_,b) in sorted(bins.items()):
        values=[];mask=[];reasons={}
        for field in SCHEMA:
            name=field.name;v=None
            if b['coverage'] < 60*min_coverage:bad(b,name,'insufficient_minute_coverage')
            if name not in b['bad']:
                if field.source_type=='gauge':
                    samples=b['gauge'].get(name,[])
                    if samples:v=b['last'][name] if field.aggregate=='last' else max(samples) if field.aggregate=='max' else sum(samples)/len(samples)
                else:
                    weight=b['weight'].get(name,0)
                    if weight>0:v=b['integral'][name]/weight*(100 if field.aggregate=='cpu_ratio' else 1)
            ok=finite(v,field.maximum)
            values.append(v if ok else None);mask.append(ok)
            if not ok:reasons[name]=sorted(b['bad'].get(name,{'no_valid_samples'}))
        rows.append({'timestamp':b['time'],'segment':b['segment'],'coverage_seconds':b['coverage'],
                     'closed':last_by_segment.get(b['segment'],-1)>=b['time']+60,
                     'values':values,'mask':mask,'reasons':reasons})
    quality['minute_buckets']=len(rows)
    quality['invalid_per_field']={name:sum(not row['mask'][i] for row in rows) for i,name in enumerate(NAMES)}
    quality['insufficient_coverage_buckets']=sum(row['coverage_seconds']<60*min_coverage for row in rows)
    return rows,quality

def read_jsonl(path):
    records=[]
    with open(path,encoding='utf-8') as f:
        for number,line in enumerate(f,1):
            if line.strip():
                try:records.append(json.loads(line))
                except json.JSONDecodeError as e:raise ValueError(f'JSONL 第 {number} 行无效') from e
    return records

def write_canonical(rows,quality,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for filename,field in [('canonical_1min.csv','values'),('canonical_1min_mask.csv','mask')]:
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(NAMES)
            for row in rows:w.writerow([('' if x is None else int(x) if isinstance(x,bool) else x) for x in row[field]])
    meta=[{k:r[k] for k in ('timestamp','segment','coverage_seconds','closed','reasons')} for r in rows]
    (out/'canonical_timestamps.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'quality.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding='utf-8')

def load_canonical(path):
    path=Path(path); result=[]
    def read_file(name):
        with (path/name).open(encoding='utf-8',newline='') as f:
            r=csv.reader(f)
            if next(r,None)!=NAMES:raise ValueError('CSV 表头与 38 通道契约不匹配')
            return list(r)
    values,masks=read_file('canonical_1min.csv'),read_file('canonical_1min_mask.csv')
    meta=json.loads((path/'canonical_timestamps.json').read_text(encoding='utf-8'))
    if not len(values)==len(masks)==len(meta):raise ValueError('CSV 与时间元数据行数不一致')
    for v,m,t in zip(values,masks,meta):
        if len(v)!=38 or len(m)!=38 or any(x not in ('0','1') for x in m):raise ValueError('CSV 格式或 mask 无效')
        parsed=[float(x) if x else None for x in v]; mask=[x=='1' for x in m]
        if any(ok and not finite(x,SCHEMA[i].maximum) for i,(x,ok) in enumerate(zip(parsed,mask))):raise ValueError('有效值无效')
        result.append({**t,'values':parsed,'mask':mask})
    return result

def fit_baseline(rows,devices,exclude=(), minimum_minutes=1440,system=None):
    selected=[r for r in rows if r.get('closed',False) and not any(a<=r['timestamp']<b for a,b in exclude) and any(r['mask'])]
    unique_times={r['timestamp'] for r in selected}
    if len(unique_times)!=len(selected):raise ValueError('基线存在重复分钟（例如时钟回拨），请先拆分处理')
    if len(unique_times)<minimum_minutes:raise ValueError(f'健康基线不足：需要至少 {minimum_minutes} 个不同有效分钟，当前 {len(unique_times)}')
    means=[];stds=[];counts=[]
    for i in range(38):
        arr=np.array([r['values'][i] for r in selected if r['mask'][i]],dtype=float);counts.append(int(arr.size))
        if not arr.size:means.append(None);stds.append(None);continue
        means.append(float(arr.mean()));s=float(arr.std());stds.append(s if s>=1e-8 else 1.)
    return {'schema_version':VERSION,'normalizer_version':NORMALIZER_VERSION,'columns':NAMES,
            'schema':[asdict(f) for f in SCHEMA],'mean':means,'std':stds,'counts':counts,'devices':devices,'system':system,
            'baseline_start':timestamp(min(unique_times)),'baseline_end_exclusive':timestamp(max(unique_times)+60),
            'baseline_minutes':len(unique_times),'exclusions':[[timestamp(a),timestamp(b)] for a,b in exclude],
            'assumption':'用户确认基线健康；不自动判断业务健康'}

def validate_stats(stats,devices=None,system=None):
    if stats.get('schema_version')!=VERSION or stats.get('normalizer_version')!=NORMALIZER_VERSION or stats.get('columns')!=NAMES:raise ValueError('normalizer 的版本或列顺序不匹配')
    if len(stats.get('mean',[]))!=38 or len(stats.get('std',[]))!=38:raise ValueError('normalizer 维度无效')
    for mean,std in zip(stats['mean'],stats['std']):
        if mean is None and std is None:continue
        if not isinstance(mean,(int,float)) or not math.isfinite(mean) or not isinstance(std,(int,float)) or not math.isfinite(std) or std<=0:raise ValueError('normalizer 数值无效')
    if devices is not None and stats.get('devices')!=devices:raise ValueError('目标设备映射与基线不一致')
    if system is not None:
        expected=(stats.get('system') or {}).get('machine_id_sha256'); actual=system.get('machine_id_sha256')
        if not expected or not actual or expected!=actual:raise ValueError('主机标识缺失或与基线不一致')
    return stats

def make_windows(rows,stats):
    validate_stats(stats); windows=[];masks=[];ends=[]
    means=stats['mean'];stds=stats['std']
    for i in range(29,len(rows)):
        group=rows[i-29:i+1]
        if any(group[j]['segment']!=group[0]['segment'] or group[j]['timestamp']!=group[0]['timestamp']+j*60 or not group[j].get('closed',False) or group[j]['coverage_seconds']<48 or not any(group[j]['mask']) for j in range(30)):continue
        arr=np.zeros((30,38),dtype=np.float32);mask=np.zeros((30,38),dtype=bool)
        for j,row in enumerate(group):
            for c in range(38):
                if row['mask'][c] and means[c] is not None:
                    arr[j,c]=(row['values'][c]-means[c])/stds[c];mask[j,c]=True
        windows.append(arr);masks.append(mask);ends.append(timestamp(group[-1]['timestamp']+60))
    return np.asarray(windows,dtype=np.float32).reshape(-1,30,38),np.asarray(masks,dtype=bool).reshape(-1,30,38),np.asarray(ends,dtype='U32')

def predict_normalized(bundle,window,mask):
    """Run already-normalized input directly; predict_window would normalize twice."""
    import torch
    x=np.asarray(window,dtype=np.float32);m=np.asarray(mask,dtype=bool)
    if x.shape!=(30,38) or m.shape!=x.shape or not np.isfinite(x).all():raise ValueError('窗口或 mask 无效')
    if bundle['window']!=30 or bundle['metric_count']!=38:raise ValueError('checkpoint 契约不匹配')
    device=next(bundle['model'].parameters()).device
    with torch.no_grad(): probabilities=torch.sigmoid(bundle['model'](torch.as_tensor(x[None],device=device),torch.as_tensor(m[None],device=device)))[0].cpu().numpy()
    return [{'horizon':int(h),'probability':float(p),'threshold':float(t),'alert':bool(p>=t)} for h,p,t in zip(bundle['horizons'],probabilities,bundle['thresholds'])]

def predict_raw_with_target_stats(bundle,window,mask,stats):
    """Use existing predict_window on raw engineering values with target baseline."""
    from src.predict import predict_window
    from src.preprocess import ZScoreNormalizer
    validate_stats(stats)
    arr=np.asarray(window,dtype=float);m=np.asarray(mask,dtype=bool)
    if arr.shape!=(30,38) or m.shape!=arr.shape:raise ValueError('窗口或 mask 形状无效')
    valid=np.array([x is not None for x in stats['mean']],dtype=bool)
    m=m & valid[None,:] & np.isfinite(arr)
    mean=np.array([x if x is not None else 0. for x in stats['mean']],dtype=float)
    std=np.array([x if x is not None else 1. for x in stats['std']],dtype=float)
    target=dict(bundle);target['normalizers']={'deployment-target':ZScoreNormalizer(mean,std)}
    return predict_window(target,arr,mask=m,entity='deployment-target')
