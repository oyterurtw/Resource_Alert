"""多机 SMD 交叉验证配置的读取与校验。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path


PROJECT_ROOT=Path(__file__).resolve().parents[1]
CONFIG_FIELDS={
    # 数据目录和7折机器交叉验证
    'data_root','cv_folds','val_machine_count',
    'machine_split_seed','window','bucket_seconds','horizons',
    # 时间窗口、批大小和训练轮数
    'train_stride','eval_stride','batch_size','epochs','patience',
    # 优化、正则化和运行设备
    'learning_rate','weight_decay','dropout','max_pos_weight',
    'clip_grad_norm','num_workers','seed','device','output_dir'}


def resolve_project_path(value):
    path=Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT/path).resolve()


@dataclass(frozen=True)
class Config:
    # 28台机器按7折轮转：每折4台测试、4台验证、20台训练。
    data_root: Path
    cv_folds: int
    val_machine_count: int
    machine_split_seed: int
    window: int
    bucket_seconds: float
    horizons: tuple[int,...]
    train_stride: int
    eval_stride: int
    batch_size: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    clip_grad_norm: float
    dropout: float
    max_pos_weight: float
    num_workers: int
    seed: int
    device: str
    output_dir: Path

    def __post_init__(self):
        # 计数、窗口长度和训练轮数必须是正整数。
        for name in (
                'cv_folds','val_machine_count','window',
                'train_stride','eval_stride','batch_size','epochs','patience'):
            value=getattr(self,name)
            if type(value) is not int or value<1:
                raise ValueError(f'{name} must be a positive integer')
        if self.cv_folds<2:
            raise ValueError('cv_folds must be at least 2')
        for name in (
                'machine_split_seed','bucket_seconds','learning_rate',
                'weight_decay','clip_grad_norm','max_pos_weight','seed'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) \
                    or not math.isfinite(value) or value<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not self.horizons or any(type(value) is not int or value<1 for value in self.horizons):
            raise ValueError('horizons must contain positive integers')
        if tuple(sorted(set(self.horizons)))!=self.horizons:
            raise ValueError('horizons must be sorted and unique')
        # horizons 是未来采样点数量；bucket_seconds=60 时就是分钟数。
        if not 0<=self.dropout<1:
            raise ValueError('dropout must be in [0,1)')
        if self.num_workers<0:
            raise ValueError('num_workers cannot be negative')
        if self.device not in ('auto','cpu','cuda'):
            raise ValueError('device must be auto, cpu or cuda')

    def with_output(self,output_dir=None):
        # 只改变输出目录，不改动机器划分和训练参数。
        if output_dir is None:return self
        return replace(self,output_dir=resolve_project_path(output_dir))

    def as_dict(self):
        values=asdict(self)
        values['data_root']=str(self.data_root)
        values['output_dir']=str(self.output_dir)
        values['horizons']=list(self.horizons)
        return values


def load_config(path,output_dir=None):
    # 相对路径统一按项目根目录解析，避免依赖启动终端所在目录。
    path=Path(path)
    values=json.loads(path.read_text(encoding='utf-8'))
    unknown=set(values)-CONFIG_FIELDS
    if unknown:
        raise ValueError(f'Unknown config fields: {sorted(unknown)}')
    missing=CONFIG_FIELDS-set(values)
    if missing:
        raise ValueError(f'Missing config fields: {sorted(missing)}')
    values['data_root']=resolve_project_path(values['data_root'])
    values['output_dir']=resolve_project_path(values['output_dir'])
    values['horizons']=tuple(values['horizons'])
    return Config(**values).with_output(output_dir)
