"""Point-level metric boundary for the learning skeleton."""
# 学习骨架的点级指标边界。
# 点级：数值点。和事件级并列。
from __future__ import annotations

import numpy as np


def sigmoid(logits):
    logits=np.asarray(logits,dtype=np.float64)
    return 1/(1+np.exp(-np.clip(logits,-50,50)))


def _select_threshold_1d(y_true,y_probability):
   """Choose one threshold on a single 1D sequence."""
   """在一维序列上选择一个阈值（内部辅助函数）。"""
   best_threshold=None
   best_F1=None
   best_precision=None
   best_recall=None

   for threshold in np.linspace(0.05,0.95,19):
      predictions=y_probability>=threshold # 预测数组，每个样本一个预测值
      '''
                     预测异常        预测正常
      真实异常          TP            FN
      真实正常          FP            TN
      '''
      TP=np.sum((y_true==1)&(predictions==1)) # 成功发现异常
      FP=np.sum((y_true==0)&(predictions==1)) # 错怪好人
      FN=np.sum((y_true==1)&(predictions==0)) # 错过坏人
      TN=np.sum((y_true==0)&(predictions==0)) # 预测正常实际也正常
      # 除零兜底：全报正常时 TP+FP=0，全无异常时 TP+FN=0，分子分母同为 0 会得 NaN，统一给 0
      precision=TP/(TP+FP) if TP+FP>0 else 0.0 # 精确率：预测为异常的样本里有多少是真的异常 =1-误报率，越高越好
      recall=TP/(TP+FN) if TP+FN>0 else 0.0 # 召回率：真实异常的样本里有多少被发现了 =1-漏报率，越高越好
      F1=2*precision*recall/(precision+recall) if precision+recall>0 else 0.0

      if best_F1 is None or F1>best_F1:
         best_F1=F1
         best_threshold=threshold
         best_precision=precision
         best_recall=recall

   return {
      'threshold':best_threshold,
      'precision':best_precision,
      'recall':best_recall,
      'F1':best_F1}


def select_threshold(y_true,y_probability): #验证集
   """Choose one threshold per horizon on validation data only.

    仅在验证数据上为每个预测视野各选一个阈值。（选超参）

    Input shapes:
    一维 [N] 时返回单个 dict；二维 [N,H] 时按列返回 dict 列表，
    每个元素对应一个 horizon。

    Pseudocode:
    伪代码：
    1. Try thresholds from 0.05 to 0.95.
       从 0.05 到 0.95 依次尝试阈值。
    2. predictions = probability >= threshold.
    3. Compute TP, FP, FN.
       计算 TP、FP、FN。
    4. Choose the threshold with the highest F1.
       选择 F1 最高的阈值。
    5. Never call this function on the test set.
       切勿在测试集上调用此函数。
   """
   y_true=np.asarray(y_true,dtype=np.float64)
   y_probability=np.asarray(y_probability,dtype=np.float64)

   if y_true.ndim==1:
      return _select_threshold_1d(y_true,y_probability)
   if y_true.shape!=y_probability.shape:
      raise ValueError('y_true and y_probability must have the same shape [N,H]')

   return [_select_threshold_1d(y_true[:,h],y_probability[:,h])
           for h in range(y_true.shape[1])]



def point_metrics(y_true,y_probability,threshold): #测试集
   """Return TP/FP/FN/TN, precision, recall and F1 for fixed threshold."""
   """返回固定阈值下的 TP/FP/FN/TN、精确率、召回率和 F1。"""

   y_true=np.asarray(y_true,dtype=np.float64)
   y_probability=np.asarray(y_probability,dtype=np.float64)
   if y_true.shape!=y_probability.shape:
      raise ValueError('y_true and y_probability must have the same shape')

   predictions=y_probability>=threshold # 预测数组，每个样本一个预测值
   TP=np.sum((y_true==1)&(predictions==1)) # 成功发现异常
   FP=np.sum((y_true==0)&(predictions==1)) # 错怪好人
   FN=np.sum((y_true==1)&(predictions==0)) # 错过坏人
   TN=np.sum((y_true==0)&(predictions==0)) # 预测正常实际也正常

   # 除零兜底：全报正常时 TP+FP=0，全无异常时 TP+FN=0，分子分母同为 0 会得 NaN，统一给 0
   precision=TP/(TP+FP) if TP+FP>0 else 0.0
   recall=TP/(TP+FN) if TP+FN>0 else 0.0 
   F1=2*precision*recall/(precision+recall) if precision+recall>0 else 0.0

   return TP,FP,FN,TN,precision,recall,F1
