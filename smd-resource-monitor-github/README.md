# Linux 系统资源监测与预测预警

操作系统课程设计项目：在 Ubuntu / Linux 上采集资源数据，按分钟聚合，使用 CNN 对未来 10、30、50 分钟内是否可能异常进行实验性预测，并在网页中展示资源趋势、当前阈值状态和模型输出。当前阈值状态与未来预测分别计算。

> 实验原型：预测可靠性未在目标机上充分验证，不适合直接用于生产告警。部分通道含义尚未确认，使用缺失 mask；原训练数据与目标机可能存在分布及采集口径差异。模型分数并非已校准的故障概率。

## 功能与目录

| 路径 | 内容 |
| --- | --- |
| `smd_deployment/collect.py` | 从 Linux `/proc` 采集指定磁盘和网卡的资源指标 |
| `smd_deployment/schema.py`、`pipeline.py` | 38 通道定义、分钟聚合、mask、标准化和模型输入 |
| `smd_deployment/classroom.py`、`classroom.html` | 实时监控与预测页面 |
| `src/` | 原 CNN、数据处理、训练与评估实现 |
| `artifacts/multi_machine_v1/fold_05/model.pt` | 原 CNN fold_05 检查点；只脱敏配置中的绝对路径，权重、维度、时距、阈值未改变 |
| `cpu_pressure_test.py`、`disk_io_test.py` | 手动确认后才运行的受限压力测试工具 |
| `train.py`、`evaluate.py`、`predict.py` | 原模型训练、评估和预测入口 |

原始采样每 10 秒一次；模型窗口是 30 个连续有效的一分钟桶，形状 `[30, 38]`，同时输入相同形状的 mask。状态量取分钟聚合，累计计数器先按时间差分计算速率。采集缺口、重启、重置或无效数据不会伪造成连续有效值。

## 依赖及环境

- Linux（课堂测试使用 Ubuntu 虚拟机），Python 3.10 或以上；Windows 应在 Linux 虚拟机中采集，采集的是虚拟机资源。
- Python 环境需有 NumPy、PyTorch；训练/评估部分还需 `requirements.txt` 所列依赖。
- 明确选择一个网络接口与一个**整块块设备**；程序不自动切换或将所有分区重复相加。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 检查可用设备；将下文的名称改为当前机器上的实际设备
ip -br link
lsblk -o NAME,TYPE,SIZE,MOUNTPOINTS
```

若 Ubuntu 缺少 venv 组件，应先按发行版安装与 Python 对应的 venv 包。PyTorch 安装方式需与机器架构及运行环境匹配。

## 1. 采集目标机健康基线

发布包不包含本项目虚拟机的采集记录或机器专属归一化参数。每台目标机器应使用自己的基线，且网络接口、磁盘与机器标识必须和推理时一致。`IFACE` / `DISK` 是示例，务必替换：

```bash
IFACE=ens33  # 替换成当前机器上的实际网卡
DISK=sda     # 替换成当前机器上的实际整块磁盘
mkdir -p runtime

python -m smd_deployment collect --mode baseline --interface "$IFACE" \
  --disk "$DISK" --interval 10 --out runtime/baseline_raw.jsonl
# 只在健康运行期间采集；完成后按 Ctrl+C 停止。
```

基线拟合要求至少 1,440 个有效分钟；实际应额外留出热身与缺失数据的时间，并覆盖典型业务周期。必须人工排除热身、维护、故障和压力测试等不适合作为健康基线的时段。不要将压力测试数据当作健康基线。

```bash
python -m smd_deployment aggregate --raw runtime/baseline_raw.jsonl \
  --out runtime/baseline_canonical

# 确认数据健康后执行；如需排除区间，在该命令末尾附加
# --exclude 起始Unix秒,结束Unix秒，可多次指定。最少 1440 个有效分钟。
python -m smd_deployment baseline --canonical runtime/baseline_canonical \
  --out runtime/baseline_stats.json --confirm-healthy
```

基线文件含目标机设备与标识信息，`runtime/` 被 `.gitignore` 排除，**不要上传真实基线、原始采样或日志**。更换机器或设备后需重新采集基线。

## 2. 启动课堂监控页面

第一次启动时先生成一个独立的观察数据文件；不要对已有文件重复执行该初始化命令：

```bash
python -m smd_deployment collect --mode observation --interface "$IFACE" \
  --disk "$DISK" --interval 10 --duration 10 --out runtime/raw_samples.jsonl

python -m smd_deployment.classroom \
  --raw runtime/raw_samples.jsonl --stats runtime/baseline_stats.json \
  --checkpoint artifacts/multi_machine_v1/fold_05/model.pt \
  --predictions runtime/predictions.jsonl --interface "$IFACE" --disk "$DISK"
```

在 Linux 浏览器中打开 `http://127.0.0.1:8765`。该命令会继续向观察文件追加数据，按 Ctrl+C 停止。再次启动时跳过第一次的 `collect` 初始化命令，直接运行 `classroom` 命令。页面上的磁盘忙碌率曲线是完整分钟的聚合值；CPU 和内存曲线为展示用指标。

服务默认只监听 `127.0.0.1`，不带用户认证。若需要从虚拟机宿主机访问，只有在可信网络并了解暴露范围时才显式添加 `--host 0.0.0.0`，同时结合系统防火墙限制访问。服务启动时会先验证基线与采集设备、机器标识是否匹配。

如果停采缺口较大，历史数据仍保留，但不会与新数据拼成连续窗口；需要重新积累 30 个连续有效分钟后才有新的 CNN 预测。当前资源卡片和阈值状态无需等待完整窗口。

## 3. 可选：有界压力实验

压力测试会占用虚拟机及宿主机资源；所有实验须在合适的空闲环境下执行，程序会逐次要求输入 `YES` 确认，不输入不启动。测试事件写入本地 JSONL（已被忽略），时间为 UTC。页面指标和预测结果均不能替代带标签的实验评估。

```bash
python cpu_pressure_test.py start --demo   # 4 逻辑 CPU、每核目标 90%、45 秒
python cpu_pressure_test.py status
python cpu_pressure_test.py stop

python disk_io_test.py start               # sda，最多 600 秒，文件最大 128 MiB
python disk_io_test.py status
python disk_io_test.py stop
```

CPU 为软件节流，不是内核强制配额；`--demo` 需要至少 4 个可用逻辑 CPU。磁盘测试当前固定检查 `/var/tmp` 位于 **sda 或其直接分区**，单任务、读写合计目标 10 MiB/s、文件上限 128 MiB，启动前及运行中检查虚拟机剩余空间。它不会检查宿主机剩余空间；测试前需人工确认宿主机有足够空间。I/O 在内核阻塞时停止可能延迟，缓存会影响实际设备统计。测试目录若不在 sda 上程序会拒绝运行，不应绕过设备检查。

## 4. 已知限制

- 当前长期缺失：`cpu_r`、`mem_u`、`mem_u_e`、`disk_q`、`eth1_fi`、`eth1_fo`、`tcp_use`。每个时刻其余通道也可能暂时不可用。
- 已实现字段不保证与 SMD 原始采集语义、单位和缩放完全一致。CPU 页面使用率不代替缺失的 `cpu_r`。
- 系统总内存并不表示当前内存使用量；磁盘忙碌率不等于磁盘空间使用率。
- CNN 检查点时距和阈值为 10/30/50 分钟与 0.35/0.60/0.25。模型权重来自 SMD 训练，目标机 Z-score 不证明模型已适配目标机。
- 正常与异常需要独立标签；人为施压不必然等于故障。连续重叠窗口不能当作相互独立的事件样本，也不能单靠一次预警判断准确率。
- 从 GitHub 下载或其他来源得到的 PyTorch 检查点涉及反序列化，只能加载可信来源的文件。

## 数据集、版权与许可证

训练代码可使用 [Server Machine Dataset（SMD）](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)。本包不包含 SMD 原始数据，附有原项目的 `datasets/SMD/LICENSE`；获取数据和引用时应查看上游项目说明。

本包没有替项目代码和模型权重指定开源许可证。公开仓库前请确认小组成员对代码、模型、数据和截图的公开授权，并由权利人决定是否添加项目许可证；上游 SMD 的许可证不自动适用于本项目的全部代码。

## 测试

```bash
python -m unittest smd_deployment.test_deployment smd_deployment.test_live \
  smd_deployment.test_classroom smd_deployment.test_local_adapt -v
```

部分原始训练测试依赖完整 SMD 数据，数据未下载时不适用。自动测试通过只说明相应功能检查通过，不代表故障预测准确率。
