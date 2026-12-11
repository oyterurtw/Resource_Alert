"""Explicit schema: source type and minute aggregation, not inferred by name."""
from dataclasses import dataclass

VERSION = 'smd38-deploy-1.0'

@dataclass(frozen=True)
class Field:
    name: str
    source_type: str
    aggregate: str
    unit: str
    note: str = ''
    maximum: float | None = None

SCHEMA = [
 Field('cpu_r','gauge','mean','tasks','严格等待队列无法从 procs_running 单独得到；待确认'),
 Field('load_1','gauge','mean','tasks'), Field('load_5','gauge','mean','tasks'), Field('load_15','gauge','mean','tasks'),
 Field('mem_shmem','gauge','mean','bytes'), Field('mem_u','gauge','mean','bytes','用户空间内存的主机级定义待确认'),
 Field('mem_u_e','gauge','max','bytes','含义及是否峰值待确认；当前不采集'), Field('total_mem','gauge','last','bytes'),
 Field('disk_q','gauge','mean','operations','排队与进行中 I/O 口径待确认'),
 Field('disk_r','counter','rate_mean','operations/s'), Field('disk_rb','counter','rate_mean','bytes/s','原数据集累计量或速率待确认'),
 Field('disk_svc','counter','io_weighted','ms/operation','采样期累计读写耗时/完成次数；与纯设备服务时间未必一致'),
 Field('disk_u','counter','busy_ratio','percent','busy_ms 差分/时间间隔；多队列设备解释待确认',100),
 Field('disk_w','counter','rate_mean','operations/s'), Field('disk_wa','counter','cpu_ratio','percent','CPU iowait jiffies/CPU 总 jiffies',100),
 Field('disk_wb','counter','rate_mean','bytes/s','原数据集累计量或速率待确认'),
 Field('si','counter','rate_mean','bytes/s'),Field('so','counter','rate_mean','bytes/s'),
 Field('eth1_fi','counter','rate_mean','frames/s','Linux packets 不等同原始链路 frames；待确认'),
 Field('eth1_fo','counter','rate_mean','frames/s','Linux packets 不等同原始链路 frames；待确认'),
 Field('eth1_pi','counter','rate_mean','bytes/s','按用户约定为字节；原缩写语义待确认'),
 Field('eth1_po','counter','rate_mean','bytes/s','按用户约定为字节；原缩写语义待确认'),
 Field('tcp_tw','gauge','mean','connections'), Field('tcp_use','gauge','mean','connections','具体含义待确认'),
 Field('active_opens','counter','rate_mean','events/s'),Field('curr_estab','gauge','mean','connections'),
 Field('in_errs','counter','rate_mean','events/s'),Field('in_segs','counter','rate_mean','segments/s'),
 Field('listen_overflows','counter','rate_mean','events/s'),Field('out_rsts','counter','rate_mean','segments/s'),
 Field('out_segs','counter','rate_mean','segments/s'),Field('passive_opens','counter','rate_mean','events/s'),
 Field('retransegs','counter','rate_mean','segments/s'),Field('tcp_timeouts','counter','rate_mean','events/s'),
 Field('udp_in_dg','counter','rate_mean','datagrams/s'),Field('udp_out_dg','counter','rate_mean','datagrams/s'),
 Field('udp_rcv_buf_errs','counter','rate_mean','events/s'),Field('udp_snd_buf_errs','counter','rate_mean','events/s')]
NAMES = [x.name for x in SCHEMA]
assert len(NAMES) == len(set(NAMES)) == 38
