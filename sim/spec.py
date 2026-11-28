"""单进程数值基准 (reference implementation)。

每个函数都是纯函数, 不依赖进程、时间或全局状态。多进程实现
(:mod:`sim.worker` / :mod:`sim.coordinator`) 调用同一组原语, 因此:

* 分布式跑出来的状态必须与本文件算出来的状态逐位相同;
* 任何“某个进程把准备好的参数写了进去”的竞态, 都会表现为状态指纹不一致。

混合精度语义
------------
* **master 权重 / 优化器状态**: fp32 精度保存;
* **计算副本**: 每步由 master 权重经 ``to_fp16`` 得到, 前向/反向都在 fp16 上做;
* **loss scaling**: 反向时把 ``loss * S`` 折进上游梯度, 于是梯度按 ``S`` 放大;
  ``|g| * S`` 超出 65504 时饱和为 ``inf`` —— 这就是要检测的溢出;
* **检测点**: 每个 micro-batch 反向累加之后检查本地累加器 (与 AMP
  ``GradScaler`` 的 unscale 检查等价, 只是提前到每个 micro-batch),
  归约之后协调者再检查一次。

跳步策略 (溢出时)
-----------------
1. 参数、Adagrad 二阶累计 **一律不动**;
2. 跨步累计梯度 ``grad_acc`` **整体清零** —— 它是在旧 scale 下累计的,
   不能留给下一步;
3. ``loss_scale`` 减半 (不低于下限), ``accum_count`` 归零, ``good_updates``
   归零, ``skipped`` 加一。

非溢出时 ``grad_acc`` 继续累加; 每 ``accumulation_steps`` 步做一次 Adagrad
更新, 更新时按当前 ``loss_scale`` 反缩放。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from ._math import (
    all_finite,
    combine,
    fingerprint,
    fp16_add,
    fp16_mul,
    to_fp16,
    to_fp32,
)

Sample = Tuple[Tuple[float, ...], float]
MicroBatch = Sequence[Sample]
Shard = Sequence[MicroBatch]


# ---------------------------------------------------------------------------
# 形状与策略
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dims:
    """一个小网络: W1(hidden x input) + b1(hidden) + W2(hidden) + b2(1)。

    默认 4 -> 5 -> 1, 共 31 个参数, 足够小到可以在测试里逐元素比对,
    又足以让 `inf * 0 -> nan` 这类真实混合精度陷阱出现。
    """

    input_dim: int = 4
    hidden_dim: int = 5
    output_dim: int = 1

    @property
    def w1_size(self) -> int:
        return self.hidden_dim * self.input_dim

    @property
    def b1_off(self) -> int:
        return self.w1_size

    @property
    def w2_off(self) -> int:
        return self.b1_off + self.hidden_dim

    @property
    def b2_off(self) -> int:
        return self.w2_off + self.hidden_dim

    @property
    def n_params(self) -> int:
        return self.b2_off + self.output_dim


DEFAULT_DIMS = Dims()


@dataclass(frozen=True)
class Hyper:
    """训练超参。全部显式给定, 保证基准可复算。"""

    lr: float = 0.05
    eps: float = 1e-8
    init_scale: float = 4096.0
    min_scale: float = 1.0
    max_scale: float = 65536.0
    growth_interval: int = 3
    accumulation_steps: int = 2


# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class State:
    """一步训练开始前的完整状态 (fp32 语义)。"""

    params: Tuple[float, ...]
    grad_acc: Tuple[float, ...]   # 跨步累计的 **带 scale** 梯度
    accum_sq: Tuple[float, ...]   # Adagrad 二阶累计 (反缩放后的平方)
    loss_scale: float
    accum_count: int              # 已累计的 micro-step 数
    good_updates: int             # 连续成功 optimizer 更新数 (用于放大 scale)
    skipped: int
    updates: int

    def __post_init__(self) -> None:
        n = len(self.params)
        for name in ("grad_acc", "accum_sq"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} 长度与 params 不一致")


def _seed_params(n: int) -> Tuple[float, ...]:
    # 不用随机数/三角函数: 只依赖整数运算, 跨平台逐位一致。
    return tuple(to_fp32((((i * 37) % 23) - 11) / 55.0) for i in range(n))


def init_state(dims: Dims = DEFAULT_DIMS, hyper: Hyper = Hyper()) -> State:
    n = dims.n_params
    return State(
        params=_seed_params(n),
        grad_acc=(0.0,) * n,
        accum_sq=(0.0,) * n,
        loss_scale=hyper.init_scale,
        accum_count=0,
        good_updates=0,
        skipped=0,
        updates=0,
    )


def zeros_like(values: Sequence[float]) -> Tuple[float, ...]:
    return (0.0,) * len(values)


# ---------------------------------------------------------------------------
# 指纹
# ---------------------------------------------------------------------------


def state_hash(state: State) -> str:
    """对会影响下一步训练的所有状态逐位指纹。"""
    return fingerprint(
        "state.v1",
        state.params,
        state.grad_acc,
        state.accum_sq,
        state.loss_scale,
        state.accum_count,
        state.good_updates,
        state.skipped,
        state.updates,
    )


def params_hash(state: State) -> str:
    """只对参数指纹 —— “谁准备/写入了哪组参数”的最小证据。"""
    return fingerprint("params.v1", state.params)


def state_summary(state: State) -> Dict[str, object]:
    return {
        "params": state.params,
        "grad_acc": state.grad_acc,
        "accum_sq": state.accum_sq,
        "loss_scale": state.loss_scale,
        "accum_count": state.accum_count,
        "good_updates": state.good_updates,
        "skipped": state.skipped,
        "updates": state.updates,
    }


def gradient_hash(grad: Sequence[float]) -> str:
    return fingerprint("grad.v1", tuple(grad))


# ---------------------------------------------------------------------------
# 前向 / 反向 (fp16)
# ---------------------------------------------------------------------------


def _forward(dims: Dims, p16: Sequence[float], x: Sequence[float]) -> Tuple[List[float], List[float], float]:
    i_dim, h_dim = dims.input_dim, dims.hidden_dim
    z: List[float] = []
    for j in range(h_dim):
        acc = p16[dims.b1_off + j]
        row = j * i_dim
        for i in range(i_dim):
            acc = fp16_add(acc, fp16_mul(p16[row + i], x[i]))
        z.append(acc)
    h = [acc if acc > 0.0 else 0.0 for acc in z]  # ReLU
    y = p16[dims.b2_off]
    for j in range(h_dim):
        y = fp16_add(y, fp16_mul(p16[dims.w2_off + j], h[j]))
    return z, h, y


def sample_gradients(
    dims: Dims,
    params: Sequence[float],
    x: Sequence[float],
    target: float,
    loss_scale: float,
) -> Tuple[float, ...]:
    """单个样本的 **带 scale** 梯度, 全程 fp16 语义。

    溢出在这里自然发生: ``dL/dy = y - t`` 乘上 ``S`` 之后饱和成 inf,
    随后 ``inf * h`` / ``inf * 0`` 会产生 inf / nan。
    """
    if len(x) != dims.input_dim:
        raise ValueError("样本维度不符")
    p16 = [to_fp16(v) for v in params]
    i_dim, h_dim = dims.input_dim, dims.hidden_dim
    z, h, y = _forward(dims, p16, x)

    # 上游梯度乘 scale; 若 |y-t|*S 超 fp16 上限, 这里就是 inf
    d_out = fp16_mul(fp16_add(y, -target), loss_scale)

    grad = [0.0] * dims.n_params
    # W2 / b2
    for j in range(h_dim):
        grad[dims.w2_off + j] = fp16_mul(d_out, h[j])
    grad[dims.b2_off] = d_out
    # 1 / b1
    for j in range(h_dim):
        dh = fp16_mul(d_out, p16[dims.w2_off + j])
        dz = fp16_mul(dh, 1.0 if z[j] > 0.0 else 0.0)
        grad[dims.b1_off + j] = dz
        row = j * i_dim
        for i in range(i_dim):
            grad[row + i] = fp16_mul(dz, x[i])
    return tuple(grad)


# ---------------------------------------------------------------------------
# 累加与归约
# ---------------------------------------------------------------------------


def _sum_grads(grads: Sequence[Sequence[float]]) -> Tuple[float, ...]:
    acc: Optional[Tuple[float, ...]] = None
    for g in grads:
        if acc is None:
            acc = tuple(fp16_add(0.0, v) for v in g)
        else:
            acc = combine((acc, g))
    if acc is None:
        raise ValueError("空 micro-batch")
    return acc


def accumulate_local(
    micro_batches: Sequence[Sequence[Sequence[float]]],
) -> Tuple[Tuple[float, ...], Optional[int]]:
    """在一个 worker 内按 micro-batch 顺序累加。

    返回 ``(accum, overflow_micro)``。``overflow_micro`` 是累加器第一次变成
    非有限值时的 micro-batch 下标 —— 这是报告“溢出发生在最后一个小批次”的依据。
    """
    acc: Optional[Tuple[float, ...]] = None
    for k, grads in enumerate(micro_batches):
        g = _sum_grads(grads)
        acc = g if acc is None else combine((acc, g))
        if not all_finite(acc):
            return acc, k
    if acc is None:
        raise ValueError("worker 没有 micro-batch")
    return acc, None


def compute_worker_gradients(
    dims: Dims,
    state: State,
    shard: Shard,
) -> Tuple[Tuple[float, ...], Optional[int]]:
    per_micro = [
        [sample_gradients(dims, state.params, x, t, state.loss_scale) for x, t in mb]
        for mb in shard
    ]
    return accumulate_local(per_micro)


# ---------------------------------------------------------------------------
# 更新 / 跳步
# ---------------------------------------------------------------------------


def _skip_reason(state: State, reduced: Sequence[float], local_overflow: bool) -> Optional[str]:
    if local_overflow:
        return "worker_reported_overflow"
    if not all_finite(reduced):
        return "reduced_gradient_nonfinite"
    # 跨步累计之后也要有限; 理论上 fp32 不会溢出, 但语义上必须检查,
    # 否则 inf 会躲过检测进入下一步。
    candidate = tuple(to_fp32(a + g) for a, g in zip(state.grad_acc, reduced))
    if not all_finite(candidate):
        return "gradient_accumulator_nonfinite"
    return None


def prepared_state(state: State, reduced: Sequence[float], hyper: Hyper) -> State:
    """**无条件**执行乐观更新, 并返回如果应用了它参数会变成什么样。

    只用于: 演示/测试“把其他进程已经准备好的参数写进去”会得到什么,
    以及给协调者做决策前的候选 (真正是否提交由 :func:`transition` 决定)。
    """
    params = list(state.params)
    accum_sq = list(state.accum_sq)
    grad_acc = [to_fp32(a + g) for a, g in zip(state.grad_acc, reduced)]
    accum_count = state.accum_count + 1
    updates = state.updates
    good = state.good_updates
    scale = state.loss_scale

    if accum_count >= hyper.accumulation_steps:
        for i in range(len(params)):
            g = to_fp32(grad_acc[i] / scale)
            accum_sq[i] = to_fp32(accum_sq[i] + g * g)
            params[i] = to_fp32(
                params[i] - hyper.lr * g / (math.sqrt(accum_sq[i]) + hyper.eps)
            )
        grad_acc = [0.0] * len(params)
        accum_count = 0
        updates += 1
        good += 1
        if good >= hyper.growth_interval:
            scale = min(scale * 2.0, hyper.max_scale)
            good = 0

    return replace(
        state,
        params=tuple(params),
        grad_acc=tuple(grad_acc),
        accum_sq=tuple(accum_sq),
        loss_scale=scale,
        accum_count=accum_count,
        good_updates=good,
        updates=updates,
    )


def skipped_state(state: State, hyper: Hyper) -> State:
    """整组跳步时唯一的合法迁移: 只动 scale/累计计数, 绝不动参数。"""
    return replace(
        state,
        grad_acc=zeros_like(state.grad_acc),
        loss_scale=max(state.loss_scale / 2.0, hyper.min_scale),
        accum_count=0,
        good_updates=0,
        skipped=state.skipped + 1,
    )


def transition(
    state: State,
    reduced: Sequence[float],
    hyper: Hyper,
    *,
    force_skip: bool = False,
) -> Tuple[State, str]:
    """由 (状态, 归约梯度, 整组是否有人报溢出) 唯一决定下一状态。

    ``force_skip`` 是组级否决: 只要有一个 worker 报溢出, 即使协调者
    手里的归约梯度看起来有限, 也必须整组跳步。
    """
    reason = _skip_reason(state, reduced, force_skip)
    if reason is not None:
        return skipped_state(state, hyper), reason
    return prepared_state(state, reduced, hyper), "applied"


# ---------------------------------------------------------------------------
# 单进程逐步基准
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepReport:
    step: int
    skip: bool
    reason: str
    overflow_at: Optional[Tuple[int, int]]   # (worker, local_micro_batch)
    state_before: State
    state_after: State
    reduced_grad: Tuple[float, ...]
    state_before_hash: str
    state_after_hash: str
    grad_hash: str


def run_step(
    dims: Dims,
    state: State,
    hyper: Hyper,
    shards: Sequence[Shard],
    step: int = 0,
) -> StepReport:
    """单进程基准的一步。``shards[w]`` 是 worker w 的 micro-batch 列表。"""
    accums: List[Tuple[float, ...]] = []
    overflow_at: Optional[Tuple[int, int]] = None
    for w, samples in enumerate(shards):
        acc, bad = compute_worker_gradients(dims, state, samples)
        accums.append(acc)
        if bad is not None and overflow_at is None:
            overflow_at = (w, bad)

    reduced = combine(accums)
    local_overflow = overflow_at is not None
    new_state, reason = transition(state, reduced, hyper, force_skip=local_overflow)
    return StepReport(
        step=step,
        skip=reason != "applied",
        reason=reason,
        overflow_at=overflow_at,
        state_before=state,
        state_after=new_state,
        reduced_grad=reduced,
        state_before_hash=state_hash(state),
        state_after_hash=state_hash(new_state),
        grad_hash=gradient_hash(reduced),
    )


def run_sequence(
    dims: Dims,
    state: State,
    hyper: Hyper,
    shards_by_step: Sequence[Sequence[Shard]],
) -> List[StepReport]:
    reports = []
    for step, shards in enumerate(shards_by_step):
        report = run_step(dims, state, hyper, shards, step)
        reports.append(report)
        state = report.state_after
    return reports
