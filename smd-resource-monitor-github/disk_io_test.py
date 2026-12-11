#!/usr/bin/env python3
"""One-device, bounded, manually confirmed disk I/O demonstration for Linux."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time

MIB = 1024 * 1024
MAX_DURATION = 600
MAX_RATE = 10 * MIB
MAX_FILE = 128 * MIB
MIN_FREE = 2 * 1024 * MIB
BLOCK = 64 * 1024
STATE = Path.home() / '.local' / 'state' / 'smd_disk_io'
TEST_DIR = Path('/var/tmp') / ('smd-disk-io-' + str(os.getuid() if hasattr(os, 'getuid') else 0))
EVENTS = Path(__file__).resolve().parent / 'disk_io_events.jsonl'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def event(kind, **fields):
    with EVENTS.open('a', encoding='utf-8') as out:
        out.write(json.dumps({'event': kind, 'timestamp_utc': stamp(), **fields}, ensure_ascii=False) + '\n')
        out.flush()


def active():
    try:
        data = json.loads((STATE / 'active.json').read_text(encoding='utf-8'))
        cmd = Path('/proc/%d/cmdline' % data['pid']).read_bytes().split(b'\0')
        return data if b'--worker' in cmd and data['token'].encode() in cmd else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def check_device(directory):
    """Accept sda or its partition only; reject overlay, tmpfs, shared folders and LVM."""
    st = directory.stat()
    sysdev = Path('/sys/dev/block/%d:%d' % (os.major(st.st_dev), os.minor(st.st_dev))).resolve(strict=True)
    expected = Path('/sys/class/block/sda').resolve(strict=True)
    if sysdev != expected and expected not in sysdev.parents:
        raise RuntimeError(f'测试目录 {directory} 未直接位于 sda 或其分区（检测到 {sysdev}）；未施压')
    free = shutil.disk_usage(directory).free
    if free < MIN_FREE + MAX_FILE:
        raise RuntimeError('虚拟机磁盘可用空间不足：需要至少 2 GiB 加测试文件余量')
    return free


def worker(args):
    lock = os.fdopen(args.lock_fd, 'w')
    stopping = [False]
    signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stopping.__setitem__(0, True))
    path = TEST_DIR / ('io-test-' + args.token + '.bin')
    fd = None
    identity = None
    start = time.monotonic()
    count_read = count_write = 0
    reason = 'duration_elapsed'
    try:
        check_device(TEST_DIR)
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_SYNC | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        info = os.fstat(fd)
        identity = (info.st_dev, info.st_ino)
        data = {'pid': os.getpid(), 'token': args.token, 'started_utc': stamp(), 'disk': 'sda',
                'duration_seconds': args.duration, 'max_file_bytes': MAX_FILE, 'combined_rate_bytes_per_second': MAX_RATE,
                'test_file': str(path)}
        event('start', **{k: v for k, v in data.items() if k != 'token'})
        tmp = STATE / ('active-' + args.token + '.json')
        tmp.write_text(json.dumps(data), encoding='utf-8')
        os.replace(tmp, STATE / 'active.json')
        block = bytes((i * 31 + 17) % 256 for i in range(BLOCK))
        offset = 0
        next_space_check = start
        next_allowed = start

        def wait_budget(size):
            nonlocal next_allowed
            next_allowed = max(next_allowed, time.monotonic()) + size / MAX_RATE
            while not stopping[0]:
                now = time.monotonic()
                if now - start >= args.duration: return False
                delay = next_allowed - now
                if delay <= 0: return True
                time.sleep(min(delay, .05))
            return False

        while not stopping[0] and time.monotonic() - start < args.duration:
            if time.monotonic() >= next_space_check:
                if shutil.disk_usage(TEST_DIR).free < MIN_FREE:
                    reason = 'low_free_space'; break
                next_space_check = time.monotonic() + 2
            if not wait_budget(BLOCK): break
            n = os.pwrite(fd, block, offset)
            if n != BLOCK: raise OSError('测试文件写入不完整')
            count_write += n
            # Ask the kernel to drop cached pages; actual read device I/O is not guaranteed.
            if hasattr(os, 'posix_fadvise'):
                try: os.posix_fadvise(fd, offset, BLOCK, os.POSIX_FADV_DONTNEED)
                except OSError: pass
            if not wait_budget(BLOCK): break
            data_read = os.pread(fd, BLOCK, offset)
            count_read += len(data_read)
            if len(data_read) != BLOCK: raise OSError('测试文件读取不完整')
            offset = (offset + BLOCK) % MAX_FILE
        if stopping[0]: reason = 'manual_stop'
    except Exception:
        reason = 'error'
        raise
    finally:
        if fd is not None: os.close(fd)
        removed = False
        try:
            if identity and path.exists():
                st = path.stat(follow_symlinks=False)
                if (st.st_dev, st.st_ino) == identity:
                    path.unlink(); removed = True
        finally:
            try:
                event('end', pid=os.getpid(), reason=reason, elapsed_seconds=round(time.monotonic()-start, 3),
                      read_bytes=count_read, write_bytes=count_write, test_file=str(path), file_removed=removed)
            finally:
                try:
                    data = active()
                    if data and data['token'] == args.token: (STATE / 'active.json').unlink(missing_ok=True)
                finally: lock.close()


def main():
    parser = argparse.ArgumentParser(description='单一 sda 磁盘 I/O 测试，限时限速；启动前必须确认。')
    parser.add_argument('action', choices=['start', 'stop', 'status'], nargs='?')
    parser.add_argument('--duration', type=int, default=600, help='秒数，1–600；默认 600 秒')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--token', help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != 'linux': parser.error('请在 Linux 虚拟机中运行')
    if not 1 <= args.duration <= MAX_DURATION: parser.error('时长必须在 1–600 秒')
    if args.worker:
        if not args.token or args.lock_fd is None: parser.error('内部参数不完整')
        worker(args); return
    if not args.action: parser.error('请选择 start、stop 或 status')
    STATE.mkdir(parents=True, exist_ok=True)
    if args.action == 'status':
        data = active()
        print('运行中：' + json.dumps({k:v for k,v in data.items() if k!='token'},ensure_ascii=False) if data else '当前没有运行中的磁盘 I/O 测试。')
        return
    if args.action == 'stop':
        data = active()
        if data:
            try: os.kill(data['pid'], signal.SIGTERM); print('已请求停止；等待当前 I/O 返回并清理文件。')
            except ProcessLookupError: print('进程已结束。')
        else: print('当前没有运行中的磁盘 I/O 测试。')
        return
    lock = (STATE / 'lock').open('w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close(); raise SystemExit('已有磁盘测试运行中，请先查看状态或停止。')
    TEST_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    try: free = check_device(TEST_DIR)
    except (OSError, RuntimeError) as exc:
        lock.close(); raise SystemExit(str(exc))
    print(f'将对 sda 上的 {TEST_DIR} 执行单任务读写，最多 {args.duration} 秒。')
    print(f'测试文件最大 128 MiB，读写合计目标速率不超过 10 MiB/s；虚拟机当前可用 {free / 1024**3:.1f} GiB。')
    print('同步写入和页面缓存会影响实际表现；VM 与宿主机磁盘均会承受负载，停止可能需等待当前 I/O 返回。')
    if input('输入 YES 确认本次磁盘施压：').strip() != 'YES':
        lock.close(); print('已取消，没有启动磁盘测试。'); return
    with EVENTS.open('a', encoding='utf-8'): pass
    token=secrets.token_hex(16)
    command=[sys.executable,str(Path(__file__).resolve()),'--worker','--token',token,
             '--lock-fd',str(lock.fileno()),'--duration',str(args.duration)]
    with (STATE / 'worker.log').open('ab') as log:
        proc=subprocess.Popen(command,pass_fds=(lock.fileno(),),start_new_session=True,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    lock.close()
    for _ in range(50):
        time.sleep(.1)
        data=active()
        if data and data['token']==token:
            print('已启动，进程号：',proc.pid,'；事件记录：',EVENTS); return
        if proc.poll() is not None: break
    raise SystemExit('未确认启动，请执行 status 并检查日志：' + str(STATE / 'worker.log'))


if __name__ == '__main__': main()
