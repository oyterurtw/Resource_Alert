"""Checkpoint loading and single-window inference boundary."""
# 检查点加载和单窗口推理边界。
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import build_model
from .preprocess import ZScoreNormalizer,apply_normalizer


def choose_device(name='auto'):
    if name=='auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device=torch.device(name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return device


def load_checkpoint(path,device='auto'):
    """Load model architecture, weights, normalizer, horizons and thresholds.

    加载模型结构、权重、归一化器、预测视野和阈值。

    Pseudocode:
    伪代码：
    1. Resolve the device and load the dict saved by torch.save in train.py.
       解析计算设备，读取 train.py 中 torch.save 保存的字典。
    2. Verify that every field required for inference is present.
       校验推理所需的每个字段都在检查点里（缺失就报错，不能靠猜）。
    3. Rebuild the model with the exact same architecture, then load weights.
       用与训练时完全一致的架构重建模型，再载入权重。
    4. Wrap the stored mean/std back into a ZScoreNormalizer object.
       把分开存储的 mean/std 重新打包成 ZScoreNormalizer 对象。
    5. Return a bundle dict consumed by predict_window.
       返回供 predict_window 使用的汇总字典。
    """

    '''解析设备，加载检查点字典。'''
    device=choose_device(device)
    checkpoint=torch.load(Path(path),map_location=device,weights_only=False)

    '''必需字段校验'''
    required=(
        'model_state_dict','metric_count','window',
        'horizons','thresholds')
    missing=[key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f'checkpoint missing required fields: {missing}')

    '''重建模型'''
    training_config=checkpoint.get('training_config',{})
    dropout=training_config.get('dropout',0.1) if isinstance(training_config,dict) else 0.1
    model=build_model(
        metric_count=checkpoint['metric_count'],
        horizons=len(checkpoint['horizons']),
        dropout=dropout).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 推理模式：关闭 dropout/batchnorm 的训练行为

    '''归一化器：新格式按机器保存，旧格式保留兼容。'''
    if 'normalizers' in checkpoint:
        normalizers={
            name:ZScoreNormalizer(
                np.asarray(values['mean'],dtype=np.float64),
                np.asarray(values['std'],dtype=np.float64))
            for name,values in checkpoint['normalizers'].items()}
    elif 'normalizer_mean' in checkpoint and 'normalizer_std' in checkpoint:
        normalizers={
            '_legacy':ZScoreNormalizer(
                np.asarray(checkpoint['normalizer_mean'],dtype=np.float64),
                np.asarray(checkpoint['normalizer_std'],dtype=np.float64))}
    else:
        raise ValueError('checkpoint has no normalizers')

    '''阈值：train.py 保存的是 dict 列表（每个 horizon 一个 {threshold,...}），
    也可能是纯数值数组；统一抽出 float 数组。'''
    raw_thresholds=checkpoint['thresholds']
    if (isinstance(raw_thresholds,(list,tuple)) and raw_thresholds
            and isinstance(raw_thresholds[0],dict)):
        thresholds=np.asarray(
            [item['threshold'] for item in raw_thresholds],dtype=np.float64)
    else:
        thresholds=np.asarray(raw_thresholds,dtype=np.float64)
    thresholds=thresholds.reshape(-1)
    if thresholds.size!=len(checkpoint['horizons']):
        raise ValueError('thresholds length must match horizons')

    return {
        'fold': checkpoint.get('fold'),
        'split_entities': checkpoint.get('split_entities', {}),
        'model': model,
        'normalizers': normalizers,
        'horizons': list(checkpoint['horizons']),
        'thresholds': thresholds,
        'window': int(checkpoint['window']),
        'metric_count': int(checkpoint['metric_count']),
        'device': str(device),
        'training_config': checkpoint.get('training_config', {})}


def predict_window(bundle,window,mask=None,entity=None):
    """Normalize one [30,38] window, run the CNN and return per-horizon results.

    对单个 [30,38] 窗口做归一化，运行 CNN 并返回每个预测视野的结果。

    Output includes probability, threshold and alert boolean for every horizon.
    输出包含每个预测视野的概率、阈值和告警布尔值。

    Pseudocode:
    伪代码：
    1. Validate that the window shape equals (bundle.window, bundle.metric_count).
       校验窗口形状是否为 (window, metric_count)。
    2. Build the missing mask: all valid if none given, else finite cells.
       构建缺失掩码：未传入时全部有效，或按有限值自动推算。
    3. Normalize with the saved per-channel mean/std; mask out NaNs.
       用保存的逐通道中位数/尺度做归一化，并屏蔽缺测位置。
    4. Add a batch dimension, move to the model device and run once.
       补上 batch 维、挪到模型设备，单次前向推理。
    5. Convert logits to probabilities via sigmoid; compare with thresholds.
       用 sigmoid 把 logits 转成概率，与每个视野的阈值比较。
    6. Return one result dict per horizon: probability, threshold, alert.
       为每个视野返回一个结果字典：概率、阈值、告警布尔值。
    """

    '''形状校验(30*38)'''
    arr=np.asarray(window,dtype=np.float64)
    expected=(bundle['window'],bundle['metric_count'])
    if arr.ndim!=2 or arr.shape!=expected:
        raise ValueError(f'window must have shape {expected}, got {arr.shape}')

    '''掩码：传入则直接用；未传时把 NaN/Inf 自动认作缺测'''
    if mask is None:
        mask_arr=np.isfinite(arr)
    else:
        mask_arr=np.asarray(mask,dtype=bool)
        if mask_arr.shape!=expected:
            raise ValueError(f'mask must have shape {expected}, got {mask_arr.shape}')

    '''归一化：优先按机器选择专属均值/标准差。'''
    if entity:
        if entity not in bundle['normalizers']:
            raise ValueError(f'normalizer not found for {entity}')
        normalizer=bundle['normalizers'][entity]
    elif len(bundle['normalizers'])==1:
        normalizer=next(iter(bundle['normalizers'].values()))
    else:
        raise ValueError('entity is required because checkpoint has multiple normalizers')
    normalized,mask_t=apply_normalizer(arr[None],mask_arr[None],normalizer)

    '''模型推理'''
    # torch.no_grad() 关闭梯度记录，推理阶段不需要自动求导。
    device=bundle['model'].parameters().__next__().device
    x=torch.as_tensor(normalized).to(device)
    m=torch.as_tensor(mask_t).to(device)
    with torch.no_grad():
        y_pred=bundle['model'](x,m)

    '''概率转换'''
    probabilities=torch.sigmoid(y_pred)[0].cpu().numpy()
    thresholds=bundle['thresholds']
    alerts=probabilities>=thresholds

    '''结果返回'''
    return [
        {'horizon':int(h),'probability':float(p),'threshold':float(t),'alert':bool(a)}
        for h,p,t,a in zip(bundle['horizons'],probabilities,thresholds,alerts)]
