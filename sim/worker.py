"""worker (模拟一个数据并行 rank)。

每一步的状态机::

    prepare(state) ──► grads(acc, finite, overflow_micro)
       │
       ▼
    stage(reduced) ──► 本地算出候选新参数, **只暂存**, 回 staged(staged_hash)
       │                (此时参数一个字节都没写; 这就是“已准备好的参数”)
       ▼
    apply ──────────► state = staged                 回 applied_ok
    abort ──────────► staged 丢弃, state = 权威跳步态  回 aborted

安全要点:
* ``stage`` 只写 ``self.staged``, 绝不碰 ``self.state``; 跳步路径只发
  ``abort``, 因此暂存的候选参数没有任何写入路径。
* ``apply`` 前若进程重启, 协调者先 ``sync`` 回决策前状态, 再重发 ``stage``;
  候选值由本地用同一确定性公式重算, 协调者逐位校验 ``staged_hash``。
* ``sync`` 会清掉暂存值 —— 这也是崩溃恢复时“丢弃已准备好的参数”的路径。
"""

from __future__ import annotations

import multiprocessing as mp
from typing import FrozenSet, Optional, Tuple

from . import spec
from .protocol import FaultPoint, FaultPlan, maybe_hit


def _state_from_wire(d: dict) -> spec.State:
    return spec.State(
        params=tuple(d["params"]),
        grad_acc=tuple(d["grad_acc"]),
        accum_sq=tuple(d["accum_sq"]),
        loss_scale=d["loss_scale"],
        accum_count=d["accum_count"],
        good_updates=d["good_updates"],
        skipped=d["skipped"],
        updates=d["updates"],
    )


def state_to_wire(s: spec.State) -> dict:
    return {
        "params": s.params,
        "grad_acc": s.grad_acc,
        "accum_sq": s.accum_sq,
        "loss_scale": s.loss_scale,
        "accum_count": s.accum_count,
        "good_updates": s.good_updates,
        "skipped": s.skipped,
        "updates": s.updates,
    }


def worker_main(
    worker: int,
    conn,
    dims: spec.Dims,
    hyper: spec.Hyper,
    shards_by_step,
    plan: Optional[FaultPlan] = None,
    spent: FrozenSet[Tuple[int, int, str]] = frozenset(),
) -> None:
    state: Optional[spec.State] = None
    staged: Optional[spec.State] = None
    step = -1
    epoch = -1

    def hit(point: str) -> None:
        maybe_hit(plan, worker, step, point, conn, spent)

    def reply(t: str, extra: Optional[dict] = None) -> None:
        msg = {"t": t, "worker": worker, "step": step, "epoch": epoch}
        if extra:
            msg.update(extra)
        conn.send(msg)

    try:
        while True:
            msg = conn.recv()
            t = msg["t"]
            epoch = msg.get("epoch", epoch)

            if t == "prepare":
                step = msg["step"]
                state = _state_from_wire(msg["state"])
                staged = None
                acc, overflow_micro = spec.compute_worker_gradients(
                    dims, state, shards_by_step[step][worker]
                )
                reply("grads", {"acc": acc,
                                "finite": overflow_micro is None,
                                "overflow_micro": overflow_micro})
                hit(FaultPoint.AFTER_GRADS)

            elif t == "stage":
                step = msg["step"]
                assert state is not None
                reduced = tuple(msg["reduced"])
                staged = spec.prepared_state(state, reduced, hyper)
                reply("staged", {"staged_hash": spec.state_hash(staged),
                                 "params_hash": spec.params_hash(staged),
                                 "staged_params": staged.params})
                hit(FaultPoint.AFTER_STAGE)

            elif t == "apply":
                step = msg["step"]
                hit(FaultPoint.AFTER_ANNOUNCE)
                if staged is None:
                    # 幂等: 重发 apply (协调者没收到上一次应答) 时, 已应用就直接确认,
                    # 绝不在此处写入任何“新”东西。
                    reply("applied_ok", {
                        "state_hash": spec.state_hash(state) if state else None,
                        "params_hash": spec.params_hash(state) if state else None,
                        "idempotent": True,
                    })
                    continue
                state = staged
                staged = None
                reply("applied_ok", {"state_hash": spec.state_hash(state),
                                     "params_hash": spec.params_hash(state)})
                hit(FaultPoint.AFTER_APPLY)

            elif t == "abort":
                step = msg["step"]
                hit(FaultPoint.AFTER_ANNOUNCE)
                staged = None
                state = _state_from_wire(msg["state"])
                reply("aborted", {"state_hash": spec.state_hash(state),
                                  "params_hash": spec.params_hash(state)})

            elif t == "sync":
                state = _state_from_wire(msg["state"])
                staged = None
                reply("synced", {"state_hash": spec.state_hash(state),
                                 "params_hash": spec.params_hash(state)})

            elif t == "hash":
                reply("hash_ok", {
                    "state_hash": spec.state_hash(state) if state else None,
                    "params_hash": spec.params_hash(state) if state else None,
                    "staged": staged is not None,
                })

            elif t == "shutdown":
                reply("bye")
                break

            else:  # pragma: no cover
                reply("error", {"reason": f"未知消息 {t}"})
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def start_worker(worker, dims, hyper, shards_by_step, plan=None, spent=frozenset(), ctx=None):
    ctx = ctx or mp.get_context("fork")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(
        target=worker_main,
        args=(worker, child_conn, dims, hyper, shards_by_step, plan, spent),
        name=f"sim-worker-{worker}",
    )
    proc.start()
    child_conn.close()
    return proc, parent_conn
