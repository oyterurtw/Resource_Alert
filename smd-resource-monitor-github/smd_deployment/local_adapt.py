"""Experimental, label-free teacher consistency adaptation on local data.

This does NOT train against future anomaly ground truth and does not replace
the source checkpoint. The new observation session ends with a strict future
holdout; all statistics are fit only on training portions.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from .pipeline import aggregate,fit_baseline,make_windows,read_jsonl
from .schema import VERSION
from src.predict import load_checkpoint

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load_session(path):
    records=read_jsonl(path)
    if not records:raise ValueError(f'采样文件为空：{path}')
    first=records[0]
    if any(r.get('schema_version')!=VERSION or r.get('devices')!=first.get('devices') or r.get('system')!=first.get('system') for r in records):
        raise ValueError('会话中的 schema、设备或主机发生变化')
    system=first.get('system') or {}
    if not system.get('machine_id_sha256'):raise ValueError('缺少目标机器标识')
    rows,quality=aggregate(records)
    rows=[r for r in rows if r['closed'] and r['coverage_seconds']>=48 and any(r['mask'])]
    return records,rows,quality

def split_rows(old_rows,new_rows):
    """Old final 40 minutes validation; new first 35 train, rest future test.

    Windows are made separately from each partition, so none cross split
    boundaries. Old first five minutes and new first five are excluded.
    """
    if len(old_rows)<110 or len(new_rows)<80:raise ValueError('有效历史/新采样分钟不足（分别需要至少 110/80）')
    old=old_rows[5:];new=new_rows[5:]
    old_train=old[:-40]; val=old[-40:]; new_train=new[:35];test=new[35:]
    groups={'old_train':old_train,'new_train':new_train,'validation':val,'test':test}
    if any(len(v)<30 for v in groups.values()):raise ValueError('时间划分后有分组不足 30 分钟')
    # Ensure independent window creation, including when session segment ids coincide.
    times={name:{r['timestamp'] for r in rows} for name,rows in groups.items()}
    for i,a in enumerate(groups):
        for b in list(groups)[i+1:]:
            if times[a]&times[b]:raise ValueError('训练、验证、测试时间发生重叠')
    return groups

def utc(x):return datetime.fromtimestamp(x,timezone.utc).isoformat().replace('+00:00','Z')

def windowize(groups,stats):
    return {name:make_windows(rows,stats) for name,rows in groups.items()}

def evaluate(model,teacher,x,m,thresholds,seed):
    if len(x)==0:raise ValueError('评估窗口为空')
    gen=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        x=torch.as_tensor(x,dtype=torch.float32);m=torch.as_tensor(m,dtype=torch.bool)
        perturb=torch.randn(x.shape,generator=gen)*.03*m
        teacher_clean=torch.sigmoid(teacher(x,m));teacher_noisy=torch.sigmoid(teacher(x+perturb,m))
        candidate_clean=torch.sigmoid(model(x,m));candidate_noisy=torch.sigmoid(model(x+perturb,m))
        threshold=torch.as_tensor(thresholds,dtype=torch.float32)
        return {'windows':len(x),'teacher_noise_mean_abs':float((teacher_noisy-teacher_clean).abs().mean()),
                'candidate_noise_mean_abs':float((candidate_noisy-candidate_clean).abs().mean()),
                'candidate_teacher_mean_abs':float((candidate_clean-teacher_clean).abs().mean()),
                'candidate_teacher_max_abs':float((candidate_clean-teacher_clean).abs().max()),
                'alert_disagreement_fraction':float(((candidate_clean>=threshold)!=(teacher_clean>=threshold)).float().mean())}

def adapt(old_file,new_file,checkpoint,out,epochs=5,lr=1e-5,seed=42):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('结果目录非空，拒绝覆盖')
    old_records,old_rows,old_quality=load_session(old_file)
    new_records,new_rows,new_quality=load_session(new_file)
    if old_records[0]['devices']!=new_records[0]['devices'] or old_records[0]['system']['machine_id_sha256']!=new_records[0]['system']['machine_id_sha256']:
        raise ValueError('两批采样不是同一台机器或设备映射不同')
    if new_records[0]['timestamp']<=old_records[-1]['timestamp']:raise ValueError('新采集必须晚于旧会话')
    groups=split_rows(old_rows,new_rows)
    train_rows=groups['old_train']+groups['new_train']
    stats=fit_baseline(train_rows,old_records[0]['devices'],minimum_minutes=60,system=old_records[0]['system'])
    stats.update(baseline_kind='unverified_local_training_only',
                 training_intervals=[{'partition':name,'start_utc':utc(groups[name][0]['timestamp']),
                                      'end_exclusive_utc':utc(groups[name][-1]['timestamp']+60)}
                                     for name in ('old_train','new_train')],
                 caution='无人工健康标签，非完整工作日，仅供实验；仅 training_intervals 参与拟合，时间跨度包含排除的间隔；验证和测试未参与参数拟合')
    windows=windowize(groups,stats)
    if any(len(windows[n][0])==0 for n in groups):raise ValueError('存在分段或缺口导致某个分组没有完整窗口')
    tx=np.concatenate([windows['old_train'][0],windows['new_train'][0]]);tm=np.concatenate([windows['old_train'][1],windows['new_train'][1]])
    vx,vm,_=windows['validation'];testx,testm,_=windows['test']
    bundle=load_checkpoint(checkpoint,'cpu')
    if (bundle['metric_count'],bundle['window'],bundle['horizons'])!=(38,30,[10,30,50]):raise ValueError('检查点模型契约不匹配')
    teacher=bundle['model'];teacher.eval();student=copy.deepcopy(teacher);student.eval()
    optimizer=torch.optim.AdamW(student.parameters(),lr=lr,weight_decay=0)
    rng=torch.Generator().manual_seed(seed)
    tx_t=torch.from_numpy(tx);tm_t=torch.from_numpy(tm)
    with torch.no_grad():target=torch.sigmoid(teacher(tx_t,tm_t)).detach()
    history=[];best=None;best_loss=float('inf')
    for epoch in range(epochs):
        order=torch.randperm(len(tx_t),generator=rng);loss_total=0.;count=0
        for begin in range(0,len(order),32):
            idx=order[begin:begin+32];x=tx_t[idx];mask=tm_t[idx]
            noise=torch.randn(x.shape,generator=rng)*.03*mask
            optimizer.zero_grad(set_to_none=True)
            out_prob=torch.sigmoid(student(x+noise,mask))
            loss=torch.mean((out_prob-target[idx])**2)
            loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1.0);optimizer.step()
            loss_total+=float(loss.detach())*len(idx);count+=len(idx)
        val_metrics=evaluate(student,teacher,vx,vm,bundle['thresholds'],seed+100)
        selection=val_metrics['candidate_noise_mean_abs']+val_metrics['candidate_teacher_mean_abs']
        history.append({'epoch':epoch+1,'training_consistency_mse':loss_total/count,'validation':val_metrics,'selection_score':selection})
        if selection<best_loss:best_loss=selection;best=copy.deepcopy(student.state_dict())
    student.load_state_dict(best);student.eval()
    test_metrics=evaluate(student,teacher,testx,testm,bundle['thresholds'],seed+200)
    original=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
    candidate=copy.deepcopy(original);candidate['model_state_dict']=copy.deepcopy(student.state_dict())
    # Keep the checkpoint contract, add a named target normalizer. Unknown channels
    # have fallback arrays but must remain mask=False, as noted in metadata.
    means=np.array([x if x is not None else 0. for x in stats['mean']]);stds=np.array([x if x is not None else 1. for x in stats['std']])
    normalizers=candidate.setdefault('normalizers',{})
    normalizers['deployment-target']={'mean':means,'std':stds}
    candidate['local_adaptation']={'method':'unlabeled_teacher_consistency','source_checkpoint_sha256':file_sha(checkpoint),
                                  'stats_file':'target_stats.json','no_anomaly_labels':True,
                                  'mask_required':True,'missing_baseline_channels':[i for i,x in enumerate(stats['mean']) if x is None]}
    report={'label_policy':'无监督一致性；无真实异常标签，不能计算异常检出率或判断预警更可靠',
            'source_checkpoint':str(Path(checkpoint).resolve()),'source_checkpoint_sha256':file_sha(checkpoint),
            'source_raw':[{'path':str(Path(x).resolve()),'sha256':file_sha(x)} for x in (old_file,new_file)],
            'partition_rule':'旧会话末 40 分钟验证；新会话去除前 5 分钟、前 35 分钟训练、余下未来测试；各区间独立切窗不重叠。验证早于部分新训练数据，结果仅实验性。',
            'partitions':{k:{'minutes':len(v),'start_utc':utc(v[0]['timestamp']),'end_exclusive_utc':utc(v[-1]['timestamp']+60),
                              'windows':len(windows[k][0])} for k,v in groups.items()},
            'parameters':{'epochs':epochs,'learning_rate':lr,'noise_std_zscore':.03,'seed':seed,'cpu_threads':1},
            'training_history':history,'test_consistency_and_drift':test_metrics,
            'quality':{'old':old_quality,'new':new_quality},
            'warning':'不得将候选模型自动替换原模型；无真实异常标签，输出不能证明准确率提高。'}
    out.mkdir(parents=True,exist_ok=True)
    torch.save(candidate,out/'candidate_checkpoint.pt')
    (out/'target_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description='本机无标签一致性适配（实验性，不覆盖原模型）')
    for flag in ('old-raw','new-raw','checkpoint','out'):p.add_argument('--'+flag,required=True)
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--learning-rate',type=float,default=1e-5)
    a=p.parse_args()
    if not 1<=a.epochs<=20 or not 0<a.learning_rate<=1e-4:p.error('训练参数超出实验范围')
    report=adapt(a.old_raw,a.new_raw,a.checkpoint,a.out,a.epochs,a.learning_rate)
    print(json.dumps({'partitions':report['partitions'],'test':report['test_consistency_and_drift'],'warning':report['warning']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
