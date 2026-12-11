"""CLI entry point for a single-window prediction."""
# 单窗口预测的 CLI 入口。
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.predict import load_checkpoint,predict_window


def main():
    """Predict one SMD window with a saved checkpoint.

    用已保存的检查点对单个 [30,38] SMD 窗口做推理。

    Pseudocode:
    伪代码：
    1. Parse --checkpoint/--input plus optional --output.
       解析 --checkpoint/--input 参数和可选的 --output。
    2. Load the checkpoint into a bundle (model, normalizer, horizons,
       thresholds). Shape checks and normalization run inside predict_window.
       加载检查点得到 bundle（模型、归一化器、视野、阈值）。
       形状校验和归一化交给 predict_window 处理。
    3. Load the .npy window; run inference once under torch.no_grad().
       加载 .npy 窗口，在 torch.no_grad() 下一次推理。
    4. Collect per-horizon probability/threshold/alert rows from
       predict_window's return value.
       从 predict_window 的返回值收集每个视野的概率/阈值/告警行。
    5. Print the per-horizon JSON; write it out when --output is given.
       打印逐视野 JSON；指定 --output 时同时写出文件。
    """
    parser=argparse.ArgumentParser(description='Predict one SMD window with a checkpoint')
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--entity',required=True,help='SMD machine ID for its Z-score')
    parser.add_argument('--input',required=True,help='.npy file shaped [30,38]')
    parser.add_argument('--output',help='optional .json result path')
    args=parser.parse_args()

    # checkpoint 内含共享模型、每台机器的 Z-score、三个阈值和 horizon。
    bundle=load_checkpoint(args.checkpoint)

    '''加载待预测窗口'''
    window=np.load(args.input)

    '''推理：对每个视野得到概率/阈值/告警'''
    # 必须按 entity 取该机器自己的均值/标准差做输入归一化。
    results=predict_window(bundle,window,entity=args.entity)

    '''汇总并输出'''
    report={
        'window_shape':list(window.shape),
        'results':results}
    text=json.dumps(report,ensure_ascii=False,indent=2)
    if args.output:
        Path(args.output).write_text(text,encoding='utf-8')
    print(text)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
