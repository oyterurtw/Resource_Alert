"""Linux host raw sampler. No automatic interface or disk substitution."""
import json
import hashlib
import os
from pathlib import Path
import platform
import time
from .schema import NAMES, VERSION

PROTO = {'active_opens':'Tcp.ActiveOpens','curr_estab':'Tcp.CurrEstab','in_errs':'Tcp.InErrs',
         'in_segs':'Tcp.InSegs','out_rsts':'Tcp.OutRsts','out_segs':'Tcp.OutSegs',
         'passive_opens':'Tcp.PassiveOpens','retransegs':'Tcp.RetransSegs',
         'listen_overflows':'TcpExt.ListenOverflows','tcp_timeouts':'TcpExt.TCPTimeouts',
         'udp_in_dg':'Udp.InDatagrams','udp_out_dg':'Udp.OutDatagrams',
         'udp_rcv_buf_errs':'Udp.RcvbufErrors','udp_snd_buf_errs':'Udp.SndbufErrors'}

def pairs(text):
    result = {}
    for line in text.splitlines():
        parts = line.replace(':',' ').split()
        if len(parts)>1:
            try: result[parts[0]] = int(parts[1])
            except ValueError: pass
    return result

def net_tables(text):
    result = {}
    lines=text.splitlines()
    for a,b in zip(lines[::2],lines[1::2]):
        head,vals=a.split(),b.split()
        if head and vals and head[0]==vals[0]:
            for k,v in zip(head[1:],vals[1:]):
                try: result[head[0].rstrip(':')+'.'+k]=int(v)
                except ValueError: pass
    return result

def safe_name(name):
    return bool(name and name not in ('.','..') and '/' not in name and '\\' not in name)

class LinuxCollector:
    def __init__(self, interface, disk, allow_container=False):
        if platform.system()!='Linux': raise RuntimeError('此采集器仅支持 Linux；Windows 采集器尚未实现')
        if not safe_name(interface) or not (Path('/sys/class/net')/interface).exists():
            raise ValueError('必须明确指定存在的网络接口，不会自动替换')
        block=Path('/sys/class/block')/disk if safe_name(disk) else None
        if not block or not block.exists() or (block/'partition').exists():
            raise ValueError('必须明确指定一个存在的整块设备；不接受分区')
        if (Path('/.dockerenv').exists() or Path('/run/.containerenv').exists()) and not allow_container:
            raise ValueError('检测到容器环境，默认拒绝将容器口径当作主机口径')
        self.interface,self.disk=interface,disk
        try: self.host_id=hashlib.sha256(Path('/etc/machine-id').read_bytes().strip()).hexdigest()
        except OSError: self.host_id=None
        self.devices={'interface':interface,'disk':disk,'disk_scope':'single_whole_block_device',
                      'host_scope':'host_proc_as_visible','container_override':bool(allow_container),
                      'network_scope':'current_network_namespace'}

    def sample(self):
        v=dict.fromkeys(NAMES); errors={}; extra={}; timestamp=time.time(); mono=time.monotonic()
        def source(name, fn):
            try: fn()
            except (OSError, ValueError, IndexError, KeyError) as e: errors[name]=str(e)
        def load():
            p=Path('/proc/loadavg').read_text().split()
            v.update(load_1=float(p[0]),load_5=float(p[1]),load_15=float(p[2]))
        def mem():
            p=pairs(Path('/proc/meminfo').read_text());v['mem_shmem']=p['Shmem']*1024;v['total_mem']=p['MemTotal']*1024
            extra['mem_available']=p.get('MemAvailable', 0)*1024 if 'MemAvailable' in p else None
        def disk():
            lines=Path('/proc/diskstats').read_text().splitlines()
            p=next((line.split() for line in lines if len(line.split())>=14 and line.split()[2]==self.disk),None)
            if p is None: raise ValueError('diskstats 中找不到设备')
            x=list(map(int,p[3:])); v.update(disk_r=x[0],disk_rb=x[2]*512,disk_w=x[4],disk_wb=x[6]*512,disk_u=x[9])
            extra.update(disk_ops=x[0]+x[4],disk_time_ms=x[3]+x[7])
        def vm():
            p=pairs(Path('/proc/vmstat').read_text());sz=os.sysconf('SC_PAGE_SIZE');v.update(si=p['pswpin']*sz,so=p['pswpout']*sz)
        def cpu():
            x=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]));extra.update(cpu_iowait=x[4],cpu_total=sum(x[:8]),cpu_idle=x[3]+x[4])
        def net():
            for line in Path('/proc/net/dev').read_text().splitlines():
                if ':' not in line: continue
                name,rest=line.split(':',1)
                if name.strip()==self.interface:
                    x=list(map(int,rest.split()));v.update(eth1_pi=x[0],eth1_po=x[8]);return
            raise ValueError('网卡不在当前网络命名空间')
        def protocols():
            p=net_tables(Path('/proc/net/snmp').read_text());p.update(net_tables(Path('/proc/net/netstat').read_text()))
            for k,n in PROTO.items():
                if n in p: v[k]=p[n]
                else: errors[k]='内核未提供该协议计数器'
        def sock():
            for line in Path('/proc/net/sockstat').read_text().splitlines():
                p=line.split()
                if p and p[0]=='TCP:': v['tcp_tw']=dict(zip(p[1::2],map(int,p[2::2]))).get('tw');return
            raise ValueError('TCP sockstat 不存在')
        for name,fn in [('load',load),('memory',mem),('disk',disk),('swap',vm),('cpu',cpu),('interface',net),('protocols',protocols),('sockstat',sock)]: source(name,fn)
        for name in ('cpu_r','mem_u','mem_u_e','disk_q','eth1_fi','eth1_fo','tcp_use'):
            errors[name]='语义或采集口径待确认，未以近似值替代'
        try: boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        except OSError as e: boot=None;errors['boot_id']=str(e)
        return {'timestamp':timestamp,'monotonic':mono,'boot_id':boot,'schema_version':VERSION,
                'values':v,'aux':extra,'errors':errors,'devices':self.devices}

def collect(out, interface, disk, interval, duration=None, allow_container=False, mode='observation', resume=False):
    if interval<=0 or interval>60: raise ValueError('采样间隔必须大于 0 且不超过 60 秒')
    c=LinuxCollector(interface,disk,allow_container)
    start=time.monotonic(); end=start+duration if duration is not None else None
    next_tick=start
    with open(out,'a' if resume else 'x',encoding='utf-8') as f:
        while end is None or time.monotonic()<end:
            record=c.sample()
            record['mode']=mode;record['sample_interval_seconds']=interval
            record['system']={'os':platform.platform(),'kernel':platform.release(),'cpu_logical':os.cpu_count(),
                              'hostname':platform.node(),'machine_id_sha256':c.host_id}
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
            next_tick+=interval;time.sleep(max(0,next_tick-time.monotonic()))
