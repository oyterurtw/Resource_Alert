"""Evaluate one fold or all folds of multi-machine cross-validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import Config,load_config,resolve_project_path
from src.data import build_future_windows,discover_entities,load_entity
from src.event_eval import match_events,summarize_events
from src.metrics import point_metrics
from src.preprocess import apply_normalizer
from src.predict import load_checkpoint


def _aggregate_point(rows):
    result=[]
    for horizon in sorted({row['horizon'] for row in rows}):
        group=[row for row in rows if row['horizon']==horizon]
        tp=sum(row['TP'] for row in group);fp=sum(row['FP'] for row in group)
        fn=sum(row['FN'] for row in group);tn=sum(row['TN'] for row in group)
        precision=tp/(tp+fp) if tp+fp else 0.
        recall=tp/(tp+fn) if tp+fn else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        result.append({
            'horizon':horizon,'TP':tp,'FP':fp,'FN':fn,'TN':tn,
            'precision':precision,'recall':recall,'F1':f1})
    return result


def _aggregate_event(rows):
    result=[]
    for horizon in sorted({row['horizon'] for row in rows}):
        group=[row for row in rows if row['horizon']==horizon]
        hits=sum(row['hits'] for row in group)
        misses=sum(row['misses'] for row in group)
        false_positives=sum(row['false_positives'] for row in group)
        precision=hits/(hits+false_positives) if hits+false_positives else 0.
        recall=hits/(hits+misses) if hits+misses else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        result.append({
            'horizon':horizon,'hits':hits,'misses':misses,
            'false_positives':false_positives,
            'event_precision':precision,'event_recall':recall,'event_F1':f1})
    return result


def evaluate_checkpoint(
        checkpoint_path,split='test',entity=None,event=False,data_root=None):
    """Evaluate the machine group stored inside one fold checkpoint."""
    bundle=load_checkpoint(checkpoint_path)
    selected_data_root=(
        data_root if data_root is not None
        else bundle['training_config']['data_root'])
    config=Config(**{
        **bundle['training_config'],
        'data_root':resolve_project_path(selected_data_root),
        'output_dir':resolve_project_path(bundle['training_config']['output_dir']),
        'horizons':tuple(bundle['horizons'])})
    by_name={item.name:item for item in discover_entities(config.data_root)}
    split_names=bundle.get('split_entities',{}).get(split)
    if not split_names:
        raise ValueError(f'checkpoint has no {split} machine split')
    entities=[by_name[name] for name in split_names if name in by_name]
    if entity:
        entities=[item for item in entities if item.name==entity]
        if not entities:
            raise ValueError(f'{entity} is not in checkpoint {split} split')

    per_machine=[];point_rows=[];event_rows=[]
    for item in entities:
        normalizer=bundle['normalizers'].get(item.name)
        if normalizer is None:
            raise ValueError(f'checkpoint has no normalizer for {item.name}')
        values,labels,info=load_entity(item,tuple(range(bundle['metric_count'])))
        x,mask,y,origins=build_future_windows(
            values,labels,0,len(labels),config.window,
            config.horizons,config.eval_stride)
        normalized,valid_mask=apply_normalizer(x,mask,normalizer)
        device=torch.device(bundle['device'])
        with torch.no_grad():
            probabilities=torch.sigmoid(
                bundle['model'](
                    torch.from_numpy(normalized).to(device),
                    torch.from_numpy(valid_mask).bool().to(device))).cpu().numpy()
        machine_point=[];machine_event=[]
        for h,horizon in enumerate(config.horizons):
            tp,fp,fn,tn,precision,recall,f1=point_metrics(
                y[:,h],probabilities[:,h],float(bundle['thresholds'][h]))
            row={
                'horizon':horizon,'threshold':float(bundle['thresholds'][h]),
                'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),
                'precision':float(precision),'recall':float(recall),'F1':float(f1)}
            machine_point.append(row);point_rows.append(row)
            if event:
                events,episodes=match_events(
                    labels,origins,probabilities[:,h],
                    float(bundle['thresholds'][h]),horizon,0,len(labels))
                summary=summarize_events(events,episodes)
                summary['horizon']=horizon
                machine_event.append(summary);event_rows.append(summary)
        per_machine.append({
            'entity':info['name'],'windows':len(origins),
            'point_level':machine_point,'event_level':machine_event})
        print(
            f'[fold {bundle.get("fold")}] {info["name"]}: '
            f'F1={[round(row["F1"],4) for row in machine_point]}',
            flush=True)
    return {
        'fold':bundle.get('fold'),'split':split,
        'entities':[item.name for item in entities],
        'windows':sum(item['windows'] for item in per_machine),
        'point_level':_aggregate_point(point_rows),
        'event_level':_aggregate_event(event_rows) if event else None,
        'per_machine':per_machine}


def main():
    parser=argparse.ArgumentParser(description='Evaluate SMD cross-validation')
    parser.add_argument('--config',default='configs/default.json')
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint')
    source.add_argument('--cv-dir')
    parser.add_argument('--split',choices=('train','val','test'),default='test')
    parser.add_argument('--entity')
    parser.add_argument('--event',action='store_true')
    parser.add_argument('--out')
    args=parser.parse_args()
    evaluation_config=load_config(args.config)

    if args.checkpoint:
        report=evaluate_checkpoint(
            args.checkpoint,args.split,args.entity,args.event,
            evaluation_config.data_root)
        text=json.dumps(report,ensure_ascii=False,indent=2)
        if args.out:
            output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
            (output/f'fold_{report["fold"]}_{args.split}_eval.json').write_text(
                text,encoding='utf-8')
        print(text)
        return 0

    if args.entity:
        parser.error('--entity cannot be used with --cv-dir')
    checkpoint_paths=sorted(Path(args.cv_dir).glob('fold_*/model.pt'))
    if not checkpoint_paths:
        raise ValueError(f'No fold_*/model.pt found under {args.cv_dir}')
    folds=[
        evaluate_checkpoint(
            path,args.split,None,args.event,
            evaluation_config.data_root)
        for path in checkpoint_paths]
    point_rows=[row for fold in folds for machine in fold['per_machine']
                for row in machine['point_level']]
    event_rows=[row for fold in folds for machine in fold['per_machine']
                for row in machine['event_level']]
    overall={
        'folds':len(folds),
        'entities':[name for fold in folds for name in fold['entities']],
        'windows':sum(fold['windows'] for fold in folds),
        'point_level':_aggregate_point(point_rows),
        'event_level':_aggregate_event(event_rows) if args.event else None,
        'fold_results':folds}
    text=json.dumps(overall,ensure_ascii=False,indent=2)
    if args.out:
        output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
        (output/f'{args.split}_cross_validation_eval.json').write_text(
            text,encoding='utf-8')
    print(text)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
