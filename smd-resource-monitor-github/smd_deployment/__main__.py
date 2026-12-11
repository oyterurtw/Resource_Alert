import argparse
import json
from pathlib import Path
import numpy as np
from .collect import collect
from .pipeline import (aggregate,read_jsonl,write_canonical,load_canonical,fit_baseline,
                       make_windows,validate_stats,predict_normalized,NORMALIZER_VERSION)
from .schema import VERSION

def main():
    p=argparse.ArgumentParser(description='SMD 38 通道部署侧采集与预处理')
    sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('collect');c.add_argument('--out',required=True);c.add_argument('--interface',required=True);c.add_argument('--disk',required=True)
    c.add_argument('--interval',type=float,default=10);c.add_argument('--duration',type=float);c.add_argument('--allow-container',action='store_true')
    c.add_argument('--mode',choices=['baseline','observation'],required=True)
    a=sub.add_parser('aggregate');a.add_argument('--raw',required=True);a.add_argument('--out',required=True);a.add_argument('--max-gap',type=float,default=30)
    b=sub.add_parser('baseline');b.add_argument('--canonical',required=True);b.add_argument('--out',required=True)
    b.add_argument('--exclude',action='append',default=[],metavar='START_EPOCH,END_EPOCH');b.add_argument('--confirm-healthy',action='store_true')
    w=sub.add_parser('windows');w.add_argument('--canonical',required=True);w.add_argument('--stats',required=True);w.add_argument('--out',required=True)
    f=sub.add_parser('infer');f.add_argument('--input',required=True);f.add_argument('--checkpoint',required=True);f.add_argument('--index',type=int,default=-1)
    args=p.parse_args()
    if args.cmd=='collect':
        if Path(args.out).exists():p.error('原始输出文件已存在；请选择新路径')
        if args.duration is not None and args.duration<=0:p.error('duration 必须为正数')
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        print('开始采集；Ctrl+C 停止。模式：',args.mode,flush=True)
        try:collect(args.out,args.interface,args.disk,args.interval,args.duration,args.allow_container,args.mode)
        except KeyboardInterrupt:print('采集已停止')
    elif args.cmd=='aggregate':
        raw=read_jsonl(args.raw)
        if not raw:raise ValueError('原始数据为空')
        if any(x.get('schema_version')!=VERSION for x in raw):raise ValueError('原始数据 schema 版本不匹配')
        devices=raw[0].get('devices')
        if not devices or any(x.get('devices')!=devices for x in raw):raise ValueError('设备映射缺失或在采集中发生变化')
        mode=raw[0].get('mode');interval=raw[0].get('sample_interval_seconds');system=raw[0].get('system')
        if mode not in ('baseline','observation') or any(x.get('mode')!=mode or x.get('sample_interval_seconds')!=interval or x.get('system')!=system for x in raw):raise ValueError('采集模式、间隔或主机元数据不一致')
        out=Path(args.out)
        if out.exists() and any(out.iterdir()):raise ValueError('输出目录非空，请选择新的目录')
        rows,q=aggregate(raw,max_gap=args.max_gap);write_canonical(rows,q,out)
        (out/'canonical_metadata.json').write_text(json.dumps({'schema_version':VERSION,'devices':devices,'mode':mode,'system':system,'sample_interval_seconds':interval,'max_gap_seconds':args.max_gap,'raw_samples':len(raw),'minute_buckets':len(rows)},ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'生成 {len(rows)} 个分钟桶；质量统计见 {out / "quality.json"}')
    elif args.cmd=='baseline':
        if not args.confirm_healthy:raise ValueError('须确认数据为健康基线并排除热身、维护和异常时段')
        target=Path(args.out)
        if target.exists():raise ValueError('基线文件已存在；请选择新文件')
        exclusions=[]
        for item in args.exclude:
            aa,bb=map(float,item.split(','))
            if aa>=bb:raise ValueError('排除区间开始时间必须小于结束时间')
            exclusions.append((aa,bb))
        meta=json.loads((Path(args.canonical)/'canonical_metadata.json').read_text(encoding='utf-8'))
        if meta.get('mode')!='baseline':raise ValueError('只能使用 baseline 模式采集的数据拟合基线')
        if not (meta.get('system') or {}).get('machine_id_sha256'):raise ValueError('采集记录缺少主机标识，不能安全建立目标机器基线')
        stats=fit_baseline(load_canonical(args.canonical),meta['devices'],exclusions,system=meta['system'])
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        print('基线完成，分钟数：',stats['baseline_minutes'])
    elif args.cmd=='windows':
        target=Path(args.out)
        if target.exists():raise ValueError('窗口文件已存在；请选择新文件')
        stats=json.loads(Path(args.stats).read_text(encoding='utf-8'))
        meta=json.loads((Path(args.canonical)/'canonical_metadata.json').read_text(encoding='utf-8'))
        validate_stats(stats,meta['devices'],meta['system']);x,m,t=make_windows(load_canonical(args.canonical),stats)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:np.savez_compressed(f,windows=x,masks=m,window_end_timestamps=t,schema_version=VERSION,normalizer_version=NORMALIZER_VERSION)
        print('已生成标准化窗口：',x.shape,'；mask：',m.shape)
    elif args.cmd=='infer':
        from src.predict import load_checkpoint
        bundle=load_checkpoint(args.checkpoint,device='cpu')
        with np.load(args.input,allow_pickle=False) as z:
            if str(z['schema_version'])!=VERSION or str(z['normalizer_version'])!=NORMALIZER_VERSION:raise ValueError('输入版本不匹配')
            x=z['windows'][args.index];m=z['masks'][args.index]
        print(json.dumps(predict_normalized(bundle,x,m),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
