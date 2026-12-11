"""Simple 38-channel CNN model. Inputs are [B,T,C]."""
# 38 维普通 CNN 模型。输入为 [B,T,C]。
from __future__ import annotations

import torch
from torch import nn


class CNN(nn.Module):
    """输入 [B,T,C] 和 mask [B,T,C]，输出三个 horizon logits。"""
    def __init__(self,metric_count=38,horizons=3,dropout=.1):
        super().__init__()
        # mask拼接到原始输入上
        self.stem=nn.Sequential(
            nn.Conv1d(metric_count*2,32,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm1d(32),nn.ReLU(),nn.Dropout(dropout),
            nn.Conv1d(32,64,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm1d(64),nn.ReLU(),nn.Dropout(dropout),
            nn.Conv1d(64,64,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm1d(64),nn.ReLU(),nn.Dropout(dropout))
        self.avg_pool=nn.AdaptiveAvgPool1d(1)
        self.max_pool=nn.AdaptiveMaxPool1d(1)
        # [B,64,30] → 两个 [B,64] → [B,128] → [B,3]。
        self.classifier=nn.Sequential(
            nn.Linear(128,64),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(64,horizons))

    def forward(self,x,mask):
        x=x.transpose(1,2);mask=mask.transpose(1,2)
        x=self.stem(torch.cat([x*mask,mask],dim=1))
        features=torch.cat([
            self.avg_pool(x).squeeze(-1),
            self.max_pool(x).squeeze(-1)],dim=1)
        return self.classifier(features)

def build_model(metric_count=38,horizons=3,dropout=.1):
    return CNN(metric_count,horizons,dropout)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)
