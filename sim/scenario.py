"""确定性的训练场景。

数据全部由整数运算导出, 不含随机数或三角函数, 因此任何进程/机器上都一样。

关键安排: 第 ``overflow_step`` 步里, 负责该 micro-batch 的 worker **最后**
一个小批次是“毒样本” (target = -40)。 ``d_out = (y - t) * S`` 在 fp16 下
饱和成 inf, 于是:

* 该 worker 的本地累加器在 **最后一个小批次之后** 才变成非有限值;
* 其余 worker 的累加器全程有限, 并且会照常准备 (stage) 自己的参数分片。

这正是要防的场景: 组内有人溢出, 别的进程已经准备好参数了, 整组仍必须跳步。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .spec import (
    DEFAULT_DIMS,
    Dims,
    Hyper,
    Shard,
    State,
    init_state,
    run_step,
    StepReport,
)

Sample = tuple


def _normal_sample(seed: int) -> Sample:
    x = tuple((((seed * 7 + i * 13) % 17) - 8) / 16.0 for i in range(DEFAULT_DIMS.input_dim))
    t = ((((seed * 5 + 1) % 7) - 3) / 10.0)
    return (x, t)


def _poison_sample() -> Sample:
    x = (0.5, -0.5, 0.5, -0.5)
    return (x, -40.0)


def _normal_micro_batch(seed: int, size: int = 2) -> Shard:
    return [_normal_sample(seed * 10 + k) for k in range(size)]


def _poison_micro_batch(seed: int) -> Shard:
    # 一个正常样本 + 一个毒样本: 让溢出落在这一批“之后”, 而不是一开始
    return [_normal_sample(seed * 10), _poison_sample()]


@dataclass(frozen=True)
class Case:
    dims: Dims
    hyper: Hyper
    state0: State
    shards_by_step: List[List[Shard]]
    overflow_step: int
    overflow_worker: int
    overflow_micro: int
    num_workers: int


def build_case(
    num_workers: int = 3,
    steps: int = 5,
    overflow_step: int = 1,
    dims: Dims = DEFAULT_DIMS,
    hyper: Hyper = Hyper(),
) -> Case:
    """构造一个 3 worker / 5 步的场景, 第 1 步的最后一个小批次溢出。

    每个 worker 的 micro-batch 数:

    * worker 0: 2 个正常批次
    * worker 1: 2 个正常批次
    * worker 2: 2 个正常批次 + 1 个毒批次   <- 溢出在最后
    """
    if num_workers < 2:
        raise ValueError("至少需要 2 个 worker")
    overflow_worker = num_workers - 1
    normal_per_worker = 2
    poison_micro = normal_per_worker  # 第 3 个 micro-batch (0-based)

    shards_by_step: List[List[Shard]] = []
    for step in range(steps):
        shards: List[Shard] = []
        for w in range(num_workers):
            batches = [
                _normal_micro_batch(step * 100 + w * 10 + k)
                for k in range(normal_per_worker)
            ]
            if step == overflow_step and w == overflow_worker:
                batches.append(_poison_micro_batch(step * 100 + w * 10 + poison_micro))
            shards.append(batches)
        shards_by_step.append(shards)

    return Case(
        dims=dims,
        hyper=hyper,
        state0=init_state(dims, hyper),
        shards_by_step=shards_by_step,
        overflow_step=overflow_step,
        overflow_worker=overflow_worker,
        overflow_micro=poison_micro,
        num_workers=num_workers,
    )


def baseline_reports(case: Case) -> List[StepReport]:
    """单进程数值基准: 逐步跑完整个序列。"""
    reports: List[StepReport] = []
    state = case.state0
    for step, shards in enumerate(case.shards_by_step):
        report = run_step(case.dims, state, case.hyper, shards, step=step)
        reports.append(report)
        state = report.state_after
    return reports


def baseline_trajectory(case: Case) -> List[tuple]:
    """(step, before_hash, after_hash, skip, reason) 的紧凑轨迹。"""
    return [
        (r.step, r.state_before_hash, r.state_after_hash, r.skip, r.reason)
        for r in baseline_reports(case)
    ]
