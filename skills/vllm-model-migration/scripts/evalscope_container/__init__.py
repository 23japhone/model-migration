"""EvalScope CPU 容器的不可变身份和任务运行公开入口。"""
from .run import job, launch_args, validate

__all__ = ['job', 'launch_args', 'validate']
