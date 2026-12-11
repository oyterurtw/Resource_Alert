"""Shared multi-machine CNN training for SMD."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import build_future_windows,load_entity,load_normal_entity
from .metrics import point_metrics,select_threshold
from .model import build_model
from .preprocess import apply_normalizer,fit_normalizer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name='auto'):
    if name=='auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device=torch.device(name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return device


def _print_metrics(prefix,y_true,probabilities,thresholds,horizons):
    # 点级指标适合训练过程观察；最终是否真正预警还要看事件级评估。
    for index,horizon in enumerate(horizons):
        _,_,_,_,precision,recall,f1=point_metrics(
            y_true[:,index],probabilities[:,index],thresholds[index])
        print(
            f'{prefix} H={horizon}: Precision={precision:.4f}, '
            f'Recall={recall:.4f}, F1={f1:.4f}',
            flush=True)


def _build_entity_data(entities,config,stride,columns):
    """Normalize each machine with its own normal-only timeline, then pool windows."""
    # 每台机器先独立拟合 Z-score，再把窗口合并，避免量纲差异互相污染。
    x_parts=[];mask_parts=[];y_parts=[];origin_parts=[];entity_parts=[]
    normalizers={}
    total_rows=0
    for entity in entities:
        '''加载实体'''
        # normal_values 只来自 train/，不包含异常标签。
        normal_values=load_normal_entity(entity,columns)
        normalizer=fit_normalizer(
            normal_values[None,:,:],
            np.ones((1,normal_values.shape[0],normal_values.shape[1]),dtype=bool))
        normalizers[entity.name]=normalizer
        values,labels,_=load_entity(entity,columns)
        '''切窗'''
        # 这里只负责构造窗口；当前时刻已经异常的点会被排除。
        x,mask,y,origins=build_future_windows(
            values,labels,0,len(labels),config.window,
            config.horizons,stride)
        if len(origins)==0:
            print(f'[skip] {entity.name}: no complete windows',flush=True)
            continue
        '''归一化'''
        normalized,valid_mask=apply_normalizer(x,mask,normalizer)
        # 把本机窗口追加到整个 train/val/test 组。
        x_parts.append(normalized);mask_parts.append(valid_mask)
        y_parts.append(y);origin_parts.append(origins)
        entity_parts.append(np.full(len(origins),entity.name,dtype=object))
        total_rows+=len(labels)
        print(
            f'[windows] {entity.name}: {len(origins)}, '
            f'positives={y.sum(axis=0).astype(int).tolist()}',
            flush=True)
    if not x_parts:
        raise ValueError('No complete windows in machine group')
    return {
        'x':np.concatenate(x_parts,axis=0),
        'mask':np.concatenate(mask_parts,axis=0),
        'y':np.concatenate(y_parts,axis=0),
        'origin':np.concatenate(origin_parts,axis=0),
        'entity':np.concatenate(entity_parts,axis=0),
        'normalizers':normalizers,
        'rows':total_rows}


def train_model(config,splits,fold_id=None):
    """Run the complete multi-machine training loop.

    运行完整的多机训练流程。

    1. set_seed(config.seed).
       设置随机种子 set_seed(config.seed)。
    2. Load each selected entity and validate dimensions.
       加载每个选定的实体并校验维度。
    3. Split each entity by time into train/val/test.
       按时间将每个实体划分为 train/val/test。
    4. Build x, mask, future labels and origins with build_future_windows.
       使用 build_future_windows 构建 x、mask、未来标签和窗口起点。
    5. Fit normalization from training windows; apply to all splits.
       从训练窗口中拟合归一化参数，并应用到所有划分。
    6. Build DataLoaders; only training loader is shuffled.
       构建 DataLoader；只有训练加载器会被打乱数据。 (此处用手写for循环代替了)
    7. Create CNN with build_model(...).
       使用 build_model(...) 创建普通 CNN。
    8. Compute per-horizon positive class weights.
       计算每个预测视野的正类权重。
    9. BCEWithLogitsLoss + AdamW + gradient clipping.
       BCEWithLogitsLoss + AdamW + 梯度裁剪。
    10. Save best validation-loss weights and early-stop.
        保存验证损失最优时的权重并执行早停。
    11. Select thresholds on validation logits.
        在验证集 logits 上选择阈值。
    12. Save checkpoint and metrics under config.output_dir.
        在 config.output_dir 下保存检查点和指标。
    """
    # 20台训练机器合并成一个训练池，4台验证机器只用于早停和阈值选择，
    # 测试机器完全不参与模型训练。
    set_seed(config.seed)
    device=choose_device(config.device)
    columns=tuple(range(38))
    '''划分数据集'''
    # 机器级20/4/4划分已在 train.py CLI 中完成，这里直接接收三组机器。
    print('[split]', {name:[entity.name for entity in group]
                      for name,group in splits.items()},flush=True)
    print('[build] training machines',flush=True)
    train=_build_entity_data(splits['train'],config,config.train_stride,columns)
    print('[build] validation machines',flush=True)
    val=_build_entity_data(splits['val'],config,config.eval_stride,columns)
    print('[build] test machines',flush=True)
    test=_build_entity_data(splits['test'],config,config.eval_stride,columns)
    # 每台机器保留自己的 Z-score 参数，推理时按 entity_id 取用。

    normalizers={**train['normalizers'],**val['normalizers'],**test['normalizers']}
    train_x=torch.from_numpy(train['x']).to(device)
    train_mask=torch.from_numpy(train['mask']).to(device)
    train_y=torch.from_numpy(train['y']).to(device)
    val_x=torch.from_numpy(val['x']).to(device)
    val_mask=torch.from_numpy(val['mask']).to(device)
    val_y=torch.from_numpy(val['y']).to(device)
    test_x=torch.from_numpy(test['x']).to(device)
    test_mask=torch.from_numpy(test['mask']).to(device)
    test_y=torch.from_numpy(test['y']).to(device)

    num_train=len(train['x']);num_val=len(val['x'])
    print(f'[dataset] train={num_train}, val={num_val}, test={len(test["x"])}',
          flush=True)
    '''正类权重'''
    positives=train_y.sum(dim=0)
    # 三个 horizon 分别计算正类权重，异常越少，权重越大。
    negatives=num_train-positives
    pos_weight=(negatives/(positives+1e-6)).clamp(max=config.max_pos_weight)
    print('[pos_weight]',pos_weight.detach().cpu().tolist(),flush=True)

    '''模型定义'''
    model=build_model(
        metric_count=len(columns),horizons=len(config.horizons),
        dropout=config.dropout).to(device)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # BCEWithLogitsLoss 直接接收 logits，内部完成 sigmoid 和 BCE。
    # 验证集使用未加权 BCE，避免 pos_weight 把少数样本的偏差放大成早停依据。
    validation_criterion=torch.nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(
        model.parameters(),lr=config.learning_rate,
        weight_decay=config.weight_decay)
    best_loss=float('inf');best_state=copy.deepcopy(model.state_dict())
    wait=0;history=[]
    '''模型训练'''
    for epoch in range(config.epochs):
        model.train()
        perm=torch.randperm(num_train,device=device)
        epoch_loss=0.;batches=0
        probability_parts=[];target_parts=[]
        for start in range(0,num_train,config.batch_size):
            indices=perm[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits=model(train_x[indices],train_mask[indices])
            loss=criterion(logits,train_y[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config.clip_grad_norm)
            optimizer.step()
            epoch_loss+=loss.item();batches+=1
            probability_parts.append(torch.sigmoid(logits).detach().cpu().numpy())
            target_parts.append(train_y[indices].detach().cpu().numpy())
        epoch_loss/=batches
        model.eval()
        with torch.no_grad():
            # 验证集用于早停，不能用测试集选择模型。
            val_logits=model(val_x,val_mask)
            val_loss=validation_criterion(val_logits,val_y).item()
            val_probability=torch.sigmoid(val_logits).cpu().numpy()
        train_probability=np.concatenate(probability_parts,axis=0)
        train_target=np.concatenate(target_parts,axis=0)
        history.append({
            'epoch':epoch+1,'train_loss':epoch_loss,'val_loss':val_loss})
        print('===================================================',flush=True)
        print(f'Epoch {epoch+1}/{config.epochs}, '
              f'Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}',
              flush=True)
        _print_metrics(
            f'Epoch {epoch+1} Train',train_target,train_probability,
            [.5]*len(config.horizons),config.horizons)
        _print_metrics(
            f'Epoch {epoch+1} Val',val['y'],val_probability,
            [.5]*len(config.horizons),config.horizons)
        if val_loss<best_loss:
            '''保存最优权重'''
            best_loss=val_loss;best_state=copy.deepcopy(model.state_dict());wait=0
        else:
            '''早停'''
            wait+=1
            if wait>=config.patience:
                print(f'Early stop at epoch {epoch+1}',flush=True)
                break

    model.load_state_dict(best_state);model.eval()
    '''用最优权重在验证集上选阈值'''
    # 用验证集为 10/30/50 分钟分别选择阈值，之后测试时固定使用。
    with torch.no_grad():
        val_logits=model(val_x,val_mask)
        val_probability=torch.sigmoid(val_logits).cpu().numpy()
    thresholds=select_threshold(val['y'],val_probability)
    _print_metrics(
        'Validation@selected-threshold',val['y'],val_probability,
        [item['threshold'] for item in thresholds],config.horizons)

    '''保存checkpoint'''
    output=Path(config.output_dir)
    # 一个共享模型 + 每台机器的归一化参数 + 机器划分一起保存。
    output.mkdir(parents=True,exist_ok=True)
    checkpoint={
        'fold':fold_id,
        'model_state_dict':best_state,
        'metric_count':len(columns),
        'window':config.window,
        'horizons':list(config.horizons),
        # 不能只保存一个全局 Z-score，不同机器的正常分布不同。
        'normalizers':{
            name:{'mean':normalizer.mean,'std':normalizer.std}
            for name,normalizer in normalizers.items()},
        'thresholds':thresholds,
        'seed':config.seed,
        'split_entities':{
            name:[entity.name for entity in group]
            for name,group in splits.items()},
        'training_config':config.as_dict()}
    torch.save(checkpoint,output/'model.pt')
    # metrics.json 记录训练曲线、窗口数、正例数和最终验证阈值。
    (output/'metrics.json').write_text(
        json.dumps({
            'fold':fold_id,
            'history':history,'thresholds':thresholds,
            'split_entities':checkpoint['split_entities'],
            'windows':{
                'train':len(train['x']),'val':len(val['x']),
                'test':len(test['x'])},
            'positives':{
                'train':train['y'].sum(axis=0).astype(int).tolist(),
                'val':val['y'].sum(axis=0).astype(int).tolist(),
                'test':test['y'].sum(axis=0).astype(int).tolist()}},
            ensure_ascii=False,indent=2),
        encoding='utf-8')
    return checkpoint
