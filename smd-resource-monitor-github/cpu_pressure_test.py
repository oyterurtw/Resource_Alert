#!/usr/bin/env python3
"""Manually controlled, time-limited Linux CPU load for monitoring experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

MAX_SECONDS = 120
MAX_PERCENT = 90
MAX_WORKERS = 4
MAX_HIGH_LOAD_SECONDS = 60
STATE = Path.home() / '.local' / 'state' / 'smd_cpu_pressure'
EVENTS = Path(__file__).resolve().parent / 'cpu_pressure_events.jsonl'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def event(kind, **fields):
    with EVENTS.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'event': kind, 'timestamp_utc': stamp(), **fields}, ensure_ascii=False) + '\n')
        stream.flush()


def active():
    try:
        data = json.loads((STATE / 'active.json').read_text(encoding='utf-8'))
        cmdline = Path('/proc/%d/cmdline' % data['pid']).read_bytes().split(b'\0')
        if data['token'].encode() not in cmdline or b'--worker' not in cmdline:
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_child(args):
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    os.sched_setaffinity(0, {args.cpu})
    start = time.monotonic()
    cpu_start = time.process_time()
    while not stop[0] and time.monotonic() - start < args.duration and os.getppid() == args.parent_pid:
        elapsed = time.monotonic() - start
        ahead = (time.process_time() - cpu_start) / (args.percent / 100) - elapsed
        if ahead > 0:
            time.sleep(min(ahead, .05))
        else:
            for i in range(1000):
                _ = i * i


def worker(args):
    # The parent passes the already-locked descriptor; it remains locked until exit.
    lock = os.fdopen(args.lock_fd, 'w')
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    cpus = sorted(os.sched_getaffinity(0))
    if not cpus:
        raise RuntimeError('没有可用的 CPU')
    if len(cpus) < args.workers:
        raise RuntimeError(f'仅有 {len(cpus)} 个可用逻辑 CPU，不能启动 {args.workers} 个任务')
    data = {'pid': os.getpid(), 'token': args.token, 'started_utc': stamp(),
            'seconds': args.duration, 'percent_per_cpu': args.percent, 'cpus': cpus[:args.workers]}
    start = time.monotonic()
    reason = 'duration_elapsed'
    children = []
    try:
        for cpu in cpus[:args.workers]:
            command = [sys.executable, str(Path(__file__).resolve()), '--load-child',
                       '--cpu', str(cpu), '--parent-pid', str(os.getpid()),
                       '--duration', str(args.duration), '--percent', str(args.percent),
                       '--workers', str(args.workers)]
            children.append(subprocess.Popen(command, stdin=subprocess.DEVNULL))
        time.sleep(.15)
        if any(child.poll() is not None for child in children):
            raise RuntimeError('压力子进程启动失败，请查看日志')
        event('start', **{k: v for k, v in data.items() if k != 'token'})
        tmp = STATE / ('active-' + args.token + '.json')
        tmp.write_text(json.dumps(data), encoding='utf-8')
        os.replace(tmp, STATE / 'active.json')
        while not stop[0] and time.monotonic() - start < args.duration:
            if any(child.poll() is not None for child in children):
                reason = 'child_exited'; break
            time.sleep(.1)
        if stop[0]:
            reason = 'manual_stop'
    except Exception:
        reason = 'error'
        raise
    finally:
        for child in children:
            if child.poll() is None: child.terminate()
        for child in children:
            try: child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        event('end', pid=os.getpid(), reason=reason, elapsed_seconds=round(time.monotonic() - start, 3),
              workers=args.workers, percent_per_cpu=args.percent)
        try:
            if active() and active()['token'] == args.token:
                (STATE / 'active.json').unlink(missing_ok=True)
        finally:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description='限时 CPU 压力测试；不自动执行。')
    parser.add_argument('action', choices=['start', 'stop', 'status'], nargs='?')
    parser.add_argument('--duration', type=int, default=120, help='运行秒数，1–120')
    parser.add_argument('--percent', type=int, default=50, help='每核心目标百分比，1–90')
    parser.add_argument('--workers', type=int, default=1, help='逻辑核心数量，1–4')
    parser.add_argument('--demo', action='store_true', help='课堂演示：4 核、每核 90%%、最多 45 秒')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--load-child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--cpu', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--parent-pid', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--token', help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('请在 Linux 虚拟机中运行')
    if args.demo:
        if args.action != 'start' or args.worker or args.load_child: parser.error('--demo 只能与 start 一起使用')
        args.workers, args.percent, args.duration = 4, 90, 45
    if not 1 <= args.duration <= MAX_SECONDS or not 1 <= args.percent <= MAX_PERCENT or not 1 <= args.workers <= MAX_WORKERS:
        parser.error('时长必须在 1–120 秒，每核心目标占用必须在 1–90%%，核心数量必须在 1–4')
    if (args.workers > 1 or args.percent > 50) and args.duration > MAX_HIGH_LOAD_SECONDS:
        parser.error('多核心或单核心超过 50%% 时，最长 60 秒')
    if args.load_child:
        if args.cpu is None or args.parent_pid is None: parser.error('内部参数不完整')
        load_child(args)
        return
    if args.worker:
        if args.lock_fd is None or not args.token:
            parser.error('内部参数不完整')
        worker(args)
        return
    if not args.action:
        parser.error('请选择 start、stop 或 status')
    STATE.mkdir(parents=True, exist_ok=True)
    if args.action == 'status':
        data = active()
        print('运行中：' + json.dumps({k: v for k, v in data.items() if k != 'token'}, ensure_ascii=False) if data else '当前没有运行中的压力进程。')
        return
    if args.action == 'stop':
        data = active()
        if data:
            try:
                os.kill(data['pid'], signal.SIGTERM)
                print('已发送停止信号；结束时间将写入', EVENTS)
            except ProcessLookupError:
                print('进程已结束。')
        else:
            print('当前没有运行中的压力进程。')
        return
    lock = (STATE / 'lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit('已有压力进程运行中，请先执行 status 或 stop。')
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < args.workers:
        lock.close()
        raise SystemExit(f'只有 {len(cpus)} 个可用逻辑 CPU，无法启动 {args.workers} 个任务。')
    print(f'将使用 {args.workers} 个逻辑 CPU，每核心目标占用约 {args.percent}%，持续最多 {args.duration} 秒。')
    print('这是软件节流，不能保证严格上限；在虚拟机内执行会同时占用宿主机 CPU。')
    if input('输入 YES 确认本次施压：').strip() != 'YES':
        lock.close()
        print('已取消，没有启动压力进程。')
        return
    # Verify that the event file is writable before creating any load.
    with EVENTS.open('a', encoding='utf-8'):
        pass
    token = secrets.token_hex(16)
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--token', token,
           '--lock-fd', str(lock.fileno()), '--duration', str(args.duration), '--percent', str(args.percent),
           '--workers', str(args.workers)]
    log = (STATE / 'worker.log').open('ab')
    proc = subprocess.Popen(cmd, pass_fds=(lock.fileno(),), start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    lock.close()
    log.close()
    for _ in range(50):
        time.sleep(.1)
        data = active()
        if data and data['token'] == token:
            print('已启动，进程号：', proc.pid, '；事件记录：', EVENTS)
            return
        if proc.poll() is not None:
            break
    raise SystemExit('启动未确认，请执行 status 并检查日志：' + str(STATE / 'worker.log'))


if __name__ == '__main__':
    main()
