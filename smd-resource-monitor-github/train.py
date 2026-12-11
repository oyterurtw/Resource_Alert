"""CLI entry point for the 38-channel CNN learning project."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json

from src.config import load_config
from src.data import (
    discover_entities,
    inspect_cv_folds,
    make_cv_folds)


def main():
    parser=argparse.ArgumentParser(description='Train the 38-channel SMD CNN')
    parser.add_argument('--config',default='configs/default.json')
    parser.add_argument('--output-dir')
    parser.add_argument('--fold',type=int,help='run only one CV fold, 1-based')
    parser.add_argument('--dry-run',action='store_true',
                        help='inspect files and samples without training')
    args=parser.parse_args()
    # 配置决定20/4/4机器划分和学习参数。
    config=load_config(args.config,output_dir=args.output_dir)
    # dry-run 只打印划分和数据规模，不加载全部窗口训练。
    summary=inspect_cv_folds(
        config.data_root,config.cv_folds,config.val_machine_count,
        config.machine_split_seed,tuple(range(38)))
    summary['config']=config.as_dict()
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if args.dry_run:
        return 0
    # 7折轮转：每折4台测试，7折后每台机器恰好测试一次。
    folds=make_cv_folds(
        discover_entities(config.data_root),config.cv_folds,
        config.val_machine_count,config.machine_split_seed)
    selected=[fold for fold in folds if args.fold is None or fold['fold']==args.fold]
    if not selected:
        parser.error(f'fold must be between 1 and {len(folds)}')
    from src.train import train_model
    run_summary=[]
    for fold in selected:
        fold_config=replace(
            config, output_dir=config.output_dir/f"fold_{fold['fold']:02d}")
        print(
            f"\n[CV] fold {fold['fold']}/{len(folds)}: "
            f"train={len(fold['train'])}, val={len(fold['val'])}, "
            f"test={len(fold['test'])}",
            flush=True)
        fold_splits={name:fold[name] for name in ('train','val','test')}
        train_model(fold_config,fold_splits,fold_id=fold['fold'])
        run_summary.append({
            'fold':fold['fold'],
            'train_entities':[entity.name for entity in fold['train']],
            'val_entities':[entity.name for entity in fold['val']],
            'test_entities':[entity.name for entity in fold['test']]})
    config.output_dir.mkdir(parents=True,exist_ok=True)
    (config.output_dir/'cv_summary.json').write_text(
        json.dumps({
            'cv_folds':config.cv_folds,
            'completed_folds':run_summary},
            ensure_ascii=False,indent=2),
        encoding='utf-8')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
