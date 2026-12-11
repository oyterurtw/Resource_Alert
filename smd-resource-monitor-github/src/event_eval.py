"""Event-level evaluation boundary for the learning skeleton."""
# 学习骨架的事件级评估边界。
from __future__ import annotations

import numpy as np


def find_anomaly_intervals(labels,start,end):
    """Return fully observed contiguous anomaly intervals inside a split.

    返回划分内完全可观测的连续异常区间。

    Pseudocode:
    伪代码：
    1. Slice labels[start:end].
       对 labels[start:end] 进行切片。
    2. Find runs of nonzero values.
       找出非零值的连续段。
    3. Return global inclusive (start,end) index pairs.
       返回全局包含端点 (start,end) 的索引对。
    4. Ignore a leading run that began before the split boundary.
       忽略在划分边界之前就已经开始的起始连续段。
    """

    '''按时间切片'''
    segment = labels[start:end]
    n = len(segment)
    intervals = [] # 异常段列表

    '''在切片内找出连续非零段=>异常事件'''
    i = 0
    while i < n:
        # 跳过标签为0的样本
        if segment[i] == 0:
            i += 1
            continue

        # j从i出发：111111110,到0停下
        j = i
        while j + 1 < n and segment[j + 1] != 0:
            j += 1

        #如果该段分布为01|11110|,则在切片位置前异常事件已经开始，切片内观测不完整，整段丢弃
        if i == 0 and start > 0 and labels[start - 1] != 0:
            i = j + 1
            continue

        #把异常区间存到intervals
        intervals.append((start + i, start + j))
        i = j + 1

    return intervals


def build_alert_episodes(origins,probabilities,threshold,merge_gap_samples=1):
    """Merge threshold crossings separated by at most merge_gap_samples.

    合并最多相隔 merge_gap_samples 个样本的阈值越界事件。

    origins 是窗口起点（对应 data.py 里 build_future_windows 返回的 Ts，
    与样本/标签处于同一时间下标域），probabilities 与 origins 一一对应。

    Pseudocode:
    伪代码：
    1. alert[i] = probabilities[i] >= threshold（一次告警）。
    2. Find runs of consecutive alert positions.
       找出连续告警位置组成的连续段。
    3. Merge two runs when the number of non-alert positions between them
       is at most merge_gap_samples.
       两段之间相隔的非告警位置不超过 merge_gap_samples 时合并为一段。
    4. Return alert episodes as global inclusive (first_origin, last_origin)
       pairs, in the same index domain as labels.
       返回告警片段：全局包含端点 (首告警起点, 末告警起点)
       的索引对，与 labels 在同一时间下标域。
    """

    '''输入校验'''
    origins = np.asarray(origins)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 1:
        raise ValueError('build_alert_episodes expects a 1D per-horizon probability vector')
    if origins.ndim != 1 or len(origins) != len(probabilities):
        raise ValueError('origins and probabilities must be equal-length 1D arrays')
    if merge_gap_samples < 0:
        raise ValueError('merge_gap_samples must be >= 0')

    '''alert mask=>概率大于阈值的位置置1'''
    alert = probabilities >= threshold
    episodes = [] # 告警段列表
    prev_end = None  # 上一个告警段中最后一个告警位置的下标

    '''找出连续告警段'''
    n = len(alert)
    i = 0
    while i < n:
        # 跳过非告警位置
        if not alert[i]:
            i += 1
            continue

        # j从i出发：111111110,到0停下
        j = i
        while j + 1 < n and alert[j + 1]:
            j += 1

        # [1111]000[111111111]  中间隔开的非告警位置数小于merge_gap_samples则合并为一段
        gap_before = (i - prev_end - 1) if prev_end is not None else None
        if gap_before is not None and gap_before <= merge_gap_samples:
            episodes[-1] = (episodes[-1][0], int(origins[j])) #把区间扩展到[上一区间起点,当前区间终点]
        else:
            episodes.append((int(origins[i]), int(origins[j])))

        prev_end = j
        i = j + 1

    return episodes


def match_events(labels,origins,probabilities,threshold,horizon,
                 split_start,split_end,merge_gap_samples=1):
    """One-to-one early-warning event matching.

    一一对应的早期预警事件匹配。

    An alert is a successful early warning only inside:
    只有在以下区间内发生的告警才算成功的早期预警：
        [event_start-horizon, event_start)

    Return event rows and alert-episode rows. Alerts outside all valid warning
    windows are false-positive episodes.
    返回事件行和告警片段行。落在所有有效预警窗口之外的告警被视为误报片段。

    horizon 是提前量宽度（样本数），不是列下标；probabilities 必须是当前
    horizon 的一维概率向量（调用方自行取出 [N,H] 的对应列）。

    Pseudocode:
    伪代码：
    1. Real events inside the split: find_anomaly_intervals(labels,...).
       find_anomaly_intervals 求出划分内完全可观测的真实异常事件。
    2. Build per-horizon alert episodes; keep only episodes whose start origin
       can still warn events of this split ([split_start-horizon, split_end)).
       用当前 horizon 的概率构建告警片段，只保留起点落在
       [split_start-horizon, split_end) 内的候选片段。
    3. Warning window of an event: [event_start-horizon, event_start).
       A candidate episode warns an event iff its start falls in that window.
       事件的预警窗口为 [event_start-horizon, event_start)；
       片段起点落进哪个事件的窗口，就算它预警了哪个事件。
    4. One-to-one greedy matching: sweep episodes chronologically and attach
       each to the earliest not-yet-matched event it warns.
       按时间顺序一一匹配：每个片段优先匹配它预警的、尚未被匹配的最早事件；
       一个事件也只接受一个片段。
    5. Events without a matched episode are misses; episodes without a matched
       event are false-positive episodes.
       未匹配到告警片段的事件 = 漏报；未匹配到事件的片段 = 误报。
    """
    labels = np.asarray(labels)
    origins = np.asarray(origins)
    probabilities = np.asarray(probabilities)

    '''输入校验'''
    if probabilities.ndim != 1:
        raise ValueError(
            'probabilities must be a 1D per-horizon vector; '
            'extract the column for this horizon before calling '
            'match_events, e.g. probabilities[:, horizon_index]')

    '''异常事件行'''
    event_rows = [{'start': s, 'end': e, 'matched': False, 'episode_start': None}  #matched：是否匹配到告警片段
                  for s, e in find_anomaly_intervals(labels, split_start, split_end)]

    '''告警片段行'''
    all_episodes = build_alert_episodes(
        origins, probabilities, threshold, merge_gap_samples)
    episode_rows = [{'start': s, 'end': e, 'matched': False, 'event_start': None}
                    for s, e in all_episodes
                    if split_start - horizon <= s < split_end]

    '''一一匹配，优先匹配最早事件'''
    for ep in episode_rows:
        for ev in event_rows:
            # 告警段起点和事件起点之间的距离不超过horizon
            if (not ev['matched']
                    and ev['start'] <= ep['start'] + horizon
                    and ep['start'] < ev['start']):
                ep['matched'] = True
                ep['event_start'] = int(ev['start'])
                ev['matched'] = True
                ev['episode_start'] = int(ep['start'])
                break

    return event_rows, episode_rows


def summarize_events(events,episodes):
    """Return event precision, recall, F1 and mean lead time.

    返回事件级精确率、召回率、F1 和平均提前量。

    输入是 match_events 返回的事件行和告警片段行。

    Pseudocode:
    伪代码：
    1. hits = matched events; misses = uncovered events;
       false_positives = unmatched episodes.
       hits 为有提前预警的事件数；misses 为无预警的事件数（漏报）；
       false_positives 为未匹配任何事件的告警片段数（误报）。
    2. Event precision = hits / (hits + false_positives).
       事件级精确率 = hits / (hits + 误报片段数)。
    3. Event recall = hits / (hits + misses).
       事件级召回率 = hits / (hits + 漏报事件数)。
    4. F1 = 2*precision*recall / (precision + recall).
    5. Mean lead time = mean(event_start - episode_start) over hits.
       平均提前量 = 命中事件的 事件开始时刻 - 告警片段开始时刻 的均值。
    """
    '''统计三类数量'''
    hits = sum(1 for ev in events if ev['matched'])
    misses = len(events) - hits
    false_positives = sum(1 for ep in episodes if not ep['matched'])

    '''事件级精确率、召回率'''
    precision = hits / (hits + false_positives) if hits + false_positives > 0 else 0.0
    recall = hits / (hits + misses) if hits + misses > 0 else 0.0

    '''F1'''
    F1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    '''平均提前量'''
    leads = [ev['start'] - ev['episode_start']
             for ev in events if ev['matched']]
    mean_lead_time = float(np.mean(leads)) if leads else 0.0

    return {
        'hits': hits,
        'misses': misses,
        'false_positives': false_positives,
        'event_precision': precision,
        'event_recall': recall,
        'event_F1': F1,
        'mean_lead_time': mean_lead_time}