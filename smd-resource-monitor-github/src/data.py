"""SMD entity discovery and the data-processing boundary for the skeleton."""
# SMD 实体发现和骨架的数据处理边界。
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np


@dataclass(frozen=True)
class EntityPaths:
    """一台机器对应的指标、标签和正常训练数据路径。"""
    name: str
    data_path: Path
    label_path: Path
    normal_path: Path


def _loadtxt(path):
    try:
        values=np.loadtxt(path,delimiter=',')
    except ValueError:
        values=np.loadtxt(path)
    return np.asarray(values)


def _first_data_line(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                parts=line.strip().replace(',',' ').split()
                return len(parts)
    raise ValueError(f'Empty matrix file: {path}')


def _row_count(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return sum(1 for line in handle if line.strip())


def discover_entities(root):
    """Pair test/<machine>.txt with test_label/<machine>.txt."""
    """将 test/<machine>.txt 与 test_label/<machine>.txt 配对。"""
    # SMD 每台机器必须同时有 test、test_label 和 train 三个文件。
    root=Path(root);data_dir=root/'test';label_dir=root/'test_label'
    if not data_dir.is_dir() or not label_dir.is_dir():
        raise ValueError(f'SMD root must contain test/ and test_label/: {root}')
    entities=[]
    for data_path in sorted(path for path in data_dir.iterdir() if path.is_file()):
        label_path=label_dir/data_path.name
        if not label_path.exists():
            raise ValueError(f'Missing label file for {data_path.name}')
        normal_path=root/'train'/data_path.name
        if not normal_path.exists():
            raise ValueError(f'Missing normal training file for {data_path.name}')
        entities.append(EntityPaths(data_path.stem,data_path,label_path,normal_path))
    if not entities:
        raise ValueError('No SMD entities found')
    names=[entity.name for entity in entities]
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate SMD entity names')
    return entities


def select_entities(root,mode='single',entity='machine-1-1'):
    entities=discover_entities(root)
    if mode=='all':return entities
    selected=[item for item in entities if item.name==entity]
    if not selected:
        available=', '.join(item.name for item in entities[:8])
        raise ValueError(f'Unknown entity {entity!r}; available examples: {available}')
    return selected


def split_machine_entities(entities,train_count,val_count,seed=42):
    """Deterministically split whole machines into train/val/test groups."""
    # 先固定随机种子打乱机器，再切分20/4/4；同一台机器不能跨集合。
    entities=list(entities)
    if train_count<1 or val_count<1:
        raise ValueError('train_count and val_count must be positive')
    if train_count+val_count>=len(entities):
        raise ValueError('train + validation machine counts must leave a test group')
    shuffled=entities.copy()
    random.Random(seed).shuffle(shuffled)
    train=shuffled[:train_count]
    val=shuffled[train_count:train_count+val_count]
    test=shuffled[train_count+val_count:]
    return {'train':train,'val':val,'test':test}


def make_cv_folds(entities,cv_folds,val_count,seed=42):
    """Create rotating machine folds; every machine is tested exactly once."""
    entities=list(entities)
    if cv_folds<2 or val_count<1:
        raise ValueError('cv_folds must be >=2 and val_count must be positive')
    shuffled=entities.copy()
    random.Random(seed).shuffle(shuffled)
    test_folds=[shuffled[index::cv_folds] for index in range(cv_folds)]
    folds=[]
    for fold_index,test_entities in enumerate(test_folds,1):
        test_names={entity.name for entity in test_entities}
        remaining=[entity for entity in shuffled if entity.name not in test_names]
        if val_count>=len(remaining):
            raise ValueError('validation machines must leave a training machine')
        random.Random(seed+fold_index).shuffle(remaining)
        folds.append({
            'fold':fold_index,
            'train':remaining[val_count:],
            'val':remaining[:val_count],
            'test':test_entities})
    return folds


def verify_entity(entity,columns=tuple(range(38))):
    """Validate dimensions without loading the entire metric matrix."""
    """在不加载整个指标矩阵的情况下校验维度的有效性。"""
    # 测试指标、测试标签和正常训练数据缺一不可。
    if not entity.data_path.exists() or not entity.label_path.exists() \
            or not entity.normal_path.exists():
        raise FileNotFoundError(entity.name)
    columns=tuple(columns)
    if not columns or max(columns)<0 or len(columns)!=len(set(columns)):
        raise ValueError('columns must be unique non-negative indices')
    column_count=_first_data_line(entity.data_path)
    if max(columns)>=column_count:
        raise ValueError(
            f'{entity.name}: selected column {max(columns)} but file has {column_count}')
    data_rows=_row_count(entity.data_path)
    label_rows=_row_count(entity.label_path)
    if data_rows!=label_rows:
        raise ValueError(
            f'{entity.name}: data rows {data_rows} != label rows {label_rows}')
    labels=np.asarray(_loadtxt(entity.label_path)).reshape(-1)
    if len(labels)!=data_rows:
        raise ValueError(f'{entity.name}: label vector length mismatch')
    return {
        'name':entity.name,'rows':data_rows,'columns':column_count,
        'selected_columns':list(columns),
        'anomaly_points':int((labels!=0).sum())}


def split_bounds(length,train_fraction=.6,val_fraction=.2):
    train_end=int(length*train_fraction)
    val_end=int(length*(train_fraction+val_fraction))
    return {
        'train':(0,train_end),
        'val':(train_end,val_end),
        'test':(val_end,length)}


def inspect_selection(root,mode='single',entity='machine-1-1',columns=tuple(range(38))):
    selection=select_entities(root,mode,entity)
    rows=[]
    for item in selection:
        rows.append(verify_entity(item,columns))
    return {
        'root':str(Path(root).resolve()),
        'entity_mode':mode,
        'entities':rows,
        'entity_count':len(rows),
        'total_points':sum(row['rows'] for row in rows),
        'total_anomaly_points':sum(row['anomaly_points'] for row in rows)}


def load_entity(entity,columns=tuple(range(38))):
    """Load one entity as values[time,channels] and binary labels[time]."""
    """将单个实体加载为 values[时间,通道] 和二进制标签 labels[时间]。"""
    info=verify_entity(entity,columns)
    values=np.asarray(_loadtxt(entity.data_path),dtype=np.float64)
    if values.ndim==1:
        values=values.reshape(1,-1)
    labels=np.asarray(_loadtxt(entity.label_path)).reshape(-1)
    return values[:,columns],(labels!=0).astype(np.int8),info


def load_normal_entity(entity,columns=tuple(range(38))):
    """Load the separate normal-only training timeline for Z-score fitting."""
    # 只用 train/ 下的正常数据拟合 Z-score，绝不使用 test 标签段拟合。
    verify_entity(entity,columns)
    values=np.asarray(_loadtxt(entity.normal_path),dtype=np.float64)
    if values.ndim==1:
        values=values.reshape(1,-1)
    return values[:,columns]


def inspect_machine_split(root,train_count,val_count,seed=42,
                          columns=tuple(range(38))):
    # dry-run 只检查20/4/4划分和数据规模，不创建模型。
    splits=split_machine_entities(
        discover_entities(root),train_count,val_count,seed)
    result={'root':str(Path(root).resolve()),'splits':{}}
    for split,entities in splits.items():
        details=[verify_entity(entity,columns) for entity in entities]
        result['splits'][split]=details
        result[f'{split}_count']=len(details)
    result['total_points']=sum(
        item['rows'] for entities in result['splits'].values() for item in entities)
    result['total_anomaly_points']=sum(
        item['anomaly_points'] for entities in result['splits'].values() for item in entities)
    return result


def inspect_cv_folds(root,cv_folds,val_count,seed=42,
                     columns=tuple(range(38))):
    """Summarize all CV folds without building any model windows."""
    entities=discover_entities(root)
    folds=make_cv_folds(entities,cv_folds,val_count,seed)
    details=[]
    for item in folds:
        rows={
            'fold':item['fold'],
            'train':[verify_entity(entity,columns) for entity in item['train']],
            'val':[verify_entity(entity,columns) for entity in item['val']],
            'test':[verify_entity(entity,columns) for entity in item['test']]}
        details.append({
            'fold':item['fold'],
            'train_count':len(rows['train']),
            'val_count':len(rows['val']),
            'test_count':len(rows['test']),
            'train_entities':[row['name'] for row in rows['train']],
            'val_entities':[row['name'] for row in rows['val']],
            'test_entities':[row['name'] for row in rows['test']]})
    return {
        'root':str(Path(root).resolve()),
        'cv_folds':cv_folds,
        'fold_count':len(details),
        'folds':details,
        'total_points':sum(row['rows'] for row in
            [verify_entity(entity,columns) for entity in entities])}


def build_future_windows(values,labels,start,end,window=30,horizons=None,stride=5,
                         exclude_current_anomalies=True):
    """Build [x, mask, y, origin] training samples.

    构建 [x, mask, y, origin] 形式的训练样本。

    Pseudocode:
    伪代码：
    1. First origin must leave a complete history window.
       第一个起点必须留出完整的历史窗口。
    2. Last origin must leave the largest future horizon observable.
       最后一个起点必须保证最大的未来预测视野可以被观测到。
    3. Skip current anomalies when exclude_current_anomalies=True.
       当 exclude_current_anomalies=True 时，跳过当前时刻的异常点。
    4. Window is values[origin-window+1:origin+1].
       窗口为 values[origin-window+1:origin+1]。
    5. target[H] = max(labels[origin+1:origin+H+1]).
    6. mask records finite values before normalization.
       mask 在归一化之前记录有限数值的位置。
    """

    '''参数说明
    horizons=[10,30,50]: 预测未来10、30、50分钟的异常情况
    window=30: 采集过去几分钟的数据
    stride=5: 滑动窗口移动的步长
    '''
    if horizons is None:
        horizons=[10,30,50]
    history_windows=[]
    future_errors=[]
    Ts=[]
    masks=[]

    T=start+window-1
    max_predict=max(horizons) #为最后一个窗口预留的未来点数量
    last_T=end-max_predict-1 #最后一个当前点
    while(T<=last_T):
        if T+max_predict>=len(labels) or (exclude_current_anomalies and labels[T]!=0) or T-window+1<start:
            T+=stride #该时刻本身已经异常/历史时长不能容纳窗口大小，跳过
            continue
        Ts.append(T)

        history_window=values[T-window+1:T+1] #历史窗口[T-29,T]  python切片右边是开区间
        mask=np.isfinite(history_window) #记录有效数值的布尔矩阵，NaN等无效值位置置零

        future_error=np.zeros(len(horizons)) #未来窗口↓ 有无异常
        for H in range(len(horizons)):
            future_error[H]=labels[T+1:T+horizons[H]+1].max() #[T+1,T+H+1]

        T+=stride #移动窗口到下一个当前点

        history_windows.append(history_window)
        future_errors.append(future_error)
        masks.append(mask)

    if not Ts:
        channels=values.shape[1]
        return (
            np.empty((0,window,channels),dtype=np.float32),
            np.empty((0,window,channels),dtype=np.bool_),
            np.empty((0,len(horizons)),dtype=np.float32),
            np.empty(0,dtype=np.int64))

    history_windows=np.asarray(history_windows)
    future_errors=np.asarray(future_errors)
    masks=np.asarray(masks)
    Ts=np.asarray(Ts)

    return history_windows,masks,future_errors,Ts
