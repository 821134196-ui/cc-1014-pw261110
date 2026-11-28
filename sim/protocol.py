"""worker <-> coordinator 的消息与故障注入。

消息是 ``dict`` (Pipe 上直接 pickle), 每种带 ``t`` 字段; 请求还带 ``epoch``
(协调者每次发送都递增)。worker 在应答里原样回显, 协调者据此丢弃重放残留。

一次正常步进
------------
coordinator -> worker : ``prepare`` (step, state)
worker -> coordinator : ``grads``   (acc, finite, overflow_micro)
coordinator -> worker : ``stage``   (step, reduced)
worker -> coordinator : ``staged``  (staged_hash, params_hash)   ← 只暂存, 未写入
coordinator -> worker : ``apply`` | ``abort``
worker -> coordinator : ``applied_ok`` (state_hash) | ``aborted`` (state_hash)

跳步路径只发 ``abort``: 每个 rank 丢弃暂存候选值, 落到协调者给的权威状态。
因此“其他进程已经准备好的参数”没有任何写入路径。

故障注入
--------
:class:`FaultPlan` 以 ``(worker, step, point)`` 为键, 每项 **全步最多触发一次**
(与重试次数无关)。协调者把已经触发过的键 (``spent``) 传给新进程, 所以重启
不会无限重放同一个故障。

* ``crash``  : ``os._exit(70)``, 不写任何状态;
* ``freeze`` : ``SIGSTOP`` 自己, 直到被协调者杀掉重启。

命中时先把 ``injected`` 回执发给协调者, 再执行破坏性动作; 协调者收到
``injected`` 才把该键记为 spent, 并在杀进程前排空管道, 确保回执不丢。
"""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Tuple

CRASH_EXIT_CODE = 70

VALID_POINTS = (
    "after_grads",     # 梯度已发出, 还没收到任何决策 (宣布之前)
    "after_announce",  # 刚读到 apply/abort, 还没处理 (宣布之后)
    "after_stage",     # 已暂存候选参数并答复 staged
    "after_apply",     # 已真正应用并答复 applied_ok
)


class FaultPoint:
    AFTER_GRADS = "after_grads"
    AFTER_ANNOUNCE = "after_announce"
    AFTER_STAGE = "after_stage"
    AFTER_APPLY = "after_apply"


@dataclass(frozen=True)
class Action:
    kind: str
    point: str
    note: str = ""


@dataclass
class FaultPlan:
    actions: Dict[Tuple[int, int, str], Action] = field(default_factory=dict)

    def add(self, worker: int, step: int, point: str, kind: str, note: str = "") -> "FaultPlan":
        if kind not in ("crash", "freeze"):
            raise ValueError(f"未知故障类型 {kind!r}")
        if point not in VALID_POINTS:
            raise ValueError(f"未知协议点 {point!r}")
        key = (worker, step, point)
        if key in self.actions:
            raise ValueError(f"重复注入 {key}")
        self.actions[key] = Action(kind, point, note)
        return self

    def lookup(self, worker: int, step: int, point: str) -> Optional[Action]:
        return self.actions.get((worker, step, point))

    def describe(self) -> list:
        return [
            {"worker": w, "step": s, "point": p, "kind": a.kind, "note": a.note}
            for (w, s, p), a in sorted(self.actions.items())
        ]


def maybe_hit(
    plan: Optional[FaultPlan],
    worker: int,
    step: int,
    point: str,
    conn,
    spent: FrozenSet[Tuple[int, int, str]] = frozenset(),
) -> bool:
    if plan is None:
        return False
    key = (worker, step, point)
    if key in spent:
        return False
    act = plan.lookup(worker, step, point)
    if act is None:
        return False
    try:
        conn.send({
            "t": "injected", "worker": worker, "step": step,
            "point": point, "fault": act.kind, "note": act.note,
        })
    except (BrokenPipeError, OSError):
        pass
    if act.kind == "crash":
        os._exit(CRASH_EXIT_CODE)
    if act.kind == "freeze":
        os.kill(os.getpid(), signal.SIGSTOP)
        return True
    raise AssertionError(act.kind)  # pragma: no cover
