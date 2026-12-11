"""Per-channel Z-score normalization for SMD windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZScoreNormalizer:
    """每个指标通道共享一份训练集 mean/std，训练完成后不再改变。"""
    mean: np.ndarray
    std: np.ndarray


def fit_normalizer(windows,masks):
    """Fit per-channel mean and standard deviation using training data only."""
    # 对每个通道分别收集 mask=True 的数值，计算 mean 和 std。
    # 计算每个通道的均值和标准差
    windows=np.asarray(windows,dtype=np.float64)
    masks=np.asarray(masks,dtype=bool)
    if windows.shape!=masks.shape:
        raise ValueError('windows and masks must have the same shape')

    channels=windows.shape[-1]
    mean=np.zeros(channels,dtype=np.float64)
    std=np.ones(channels,dtype=np.float64)
    for channel in range(channels):
        values=windows[...,channel][masks[...,channel]]
        if values.size==0:
            continue
        mean[channel]=float(np.mean(values))
        spread=float(np.std(values))
        # 常数通道的 std 为0，改用1，归一化退化为减均值。
        std[channel]=spread if spread>=1e-8 else 1.0
    return ZScoreNormalizer(mean=mean,std=std)


def apply_normalizer(windows,masks,normalizer):
    """Apply (x - mean) / std and replace missing values with zero."""
    # 每个指标使用自己的 mean/std。
    # 对每个通道进行归一化
    windows=np.asarray(windows,dtype=np.float64)
    masks=np.asarray(masks,dtype=bool)
    if windows.shape!=masks.shape:
        raise ValueError('windows and masks must have the same shape')
    normalized=(windows-normalizer.mean)/normalizer.std
    # 缺失值只是临时填0
    normalized=np.where(masks,normalized,0.0)
    return normalized.astype(np.float32),masks
