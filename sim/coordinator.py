"""协调者：整组唯一的提交权威。

每一步:

1. **起点核对** —— 所有副本的指纹必须等于协调者确认过的 ``before``;
2. **收梯度** —— 广播 ``prepare``, 收齐每 rank 的累加梯度与溢出报告;
   此阶段任何进程故障 → 整步重放 (梯度确定性, 结果不变);
3. **算候选** —— ``prepared = prepared_state(before, reduced)``, 这是“如果
   应用, 参数会变成什么”;
4. **暂存** —— 广播 ``stage(reduced)``, 每个 rank 在本地算出并 *暂存* 候选参数,
   回报 ``staged_hash``; 协调者核对三者一致。**此时还没有任何参数被写入。**
5. **宣布决策** (写入 journal 之后):
   - 溢出 → ``abort``: 广播权威跳步状态, 各 rank **丢弃** 暂存候选值;
   - 正常 → ``apply``: 各 rank 把暂存的候选值落盘。
6. **终点核对** —— 所有副本指纹必须等于 ``post``。

安全不变式
----------
* **整组否决**: 任一 rank 报本地溢出, 或归约梯度非有限 → 整步 skip, 只发
  ``abort``, 从不发 ``apply``。暂存的候选参数没有任何写入路径。
* **提交前记账**: 决策先写 ``journal`` 再广播, 恢复时以 journal + 权威状态为准。
* **恢复**: 决策宣布前的故障 → 整步重放; 宣布后 → 重启的 rank 先 ``sync``
  到预条件状态, 再重发该阶段请求 (stage) 或直接 ``sync`` 到最终状态
  (abort/apply)。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import spec
from ._math import combine
from .protocol import FaultPlan
from .scenario import Case
from .worker import start_worker, state_to_wire


class ProtocolError(RuntimeError):
    pass


class _WorkerLost(Exception):
    def __init__(self, worker: int, reason: str):
        super().__init__(f"worker {worker} 丢失: {reason}")
        self.worker = worker
        self.reason = reason


class EventLog:
    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []
        self._seq = 0

    def add(self, kind: str, **fields) -> Dict[str, Any]:
        self._seq += 1
        event = {"seq": self._seq, "kind": kind}
        event.update(fields)
        self.events.append(event)
        return event

    def of(self, *kinds: str) -> List[Dict[str, Any]]:
        return [e for e in self.events if e["kind"] in kinds]


@dataclass
class StepRecord:
    step: int
    reason: str
    skip: bool
    attempts: int
    state_before: spec.State
    state_after: spec.State
    state_before_hash: str
    state_after_hash: str
    prepared_hash: str
    prepared_params_hash: str
    before_params_hash: str
    after_params_hash: str
    overflow_at: Optional[Tuple[int, int]]
    reduced: Tuple[float, ...]
    reduced_hash: str
    accs: Tuple[Tuple[float, ...], ...]
    finite: Tuple[bool, ...]
    staged_params_hashes: Dict[int, str] = field(default_factory=dict)
    replica_hashes_after: Dict[int, str] = field(default_factory=dict)


@dataclass
class RunResult:
    final_state: spec.State
    steps: List[StepRecord]
    events: List[Dict[str, Any]]

    @property
    def final_hash(self) -> str:
        return spec.state_hash(self.final_state)

    def events_of(self, *kinds: str) -> List[Dict[str, Any]]:
        return [e for e in self.events if e["kind"] in kinds]


@dataclass
class _Handle:
    index: int
    proc: Any
    conn: Any
    generation: int = 0


class Coordinator:
    def __init__(
        self,
        case: Case,
        *,
        plan: Optional[FaultPlan] = None,
        comm_timeout: float = 10.0,
        max_attempts: int = 10,
        ctx=None,
    ) -> None:
        self.case = case
        self.plan = plan
        self.comm_timeout = comm_timeout
        self.max_attempts = max_attempts
        self.ctx = ctx or mp.get_context("fork")
        self.state = case.state0
        self.events = EventLog()
        self.handles: Dict[int, _Handle] = {}
        self._expect: Dict[int, int] = {}
        self.records: List[StepRecord] = []
        self.journal: List[Dict[str, Any]] = []
        self._spent = set()
        self._epoch = 0
        self._attempt = 0
        self._step = -1
        self._closed = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def _spawn(self, w: int) -> None:
        proc, conn = start_worker(
            w, self.case.dims, self.case.hyper,
            self.case.shards_by_step, self.plan, frozenset(self._spent), ctx=self.ctx,
        )
        generation = self.handles[w].generation + 1 if w in self.handles else 0
        self.handles[w] = _Handle(w, proc, conn, generation)
        self._expect[w] = self._epoch
        self.events.add("spawn", worker=w, generation=generation, pid=proc.pid,
                        spent=len(self._spent))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for h in self.handles.values():
            if h.proc.is_alive():
                try:
                    h.conn.send({"t": "shutdown"})
                except (BrokenPipeError, OSError, ValueError):
                    pass
        for h in self.handles.values():
            h.proc.join(timeout=0.5)
            if h.proc.is_alive():
                h.proc.kill()
                h.proc.join(timeout=1.0)
            try:
                h.conn.close()
            except OSError:
                pass
        self.events.add("closed")

    def start(self) -> "Coordinator":
        """启动所有 worker 并把它们对齐到当前权威状态。"""
        for w in range(self.case.num_workers):
            if w not in self.handles:
                self._spawn(w)
        for w in range(self.case.num_workers):
            self._sync(w, self.state, "startup")
        return self

    def __enter__(self) -> "Coordinator":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 通信
    # ------------------------------------------------------------------

    def _send(self, w: int, msg: Dict[str, Any]) -> bool:
        h = self.handles[w]
        self._epoch += 1
        out = dict(msg)
        out["epoch"] = self._epoch
        self._expect[w] = self._epoch
        # 已知已死的进程不要再发: 直接走恢复路径, 避免白等一个超时。
        if not h.proc.is_alive() and h.proc.exitcode is not None:
            self.events.add("send_to_dead", worker=w, message=out.get("t"),
                            exitcode=h.proc.exitcode)
            return False
        try:
            h.conn.send(out)
            return True
        except (BrokenPipeError, OSError, ValueError):
            self.events.add("send_failed", worker=w, message=out.get("t"))
            return False

    def _recv_one(self, w: int, timeout: float) -> Dict[str, Any]:
        """收一条与 **最新请求** 对应的消息; 丢弃更早 epoch 的重放残留。

        重放整步时, 上一轮请求的应答可能还躺在管道里 —— epoch 比较把它们
        识别并丢弃, 否则会把旧梯度当成新梯度。
        """
        h = self.handles[w]
        expect_epoch = self._expect[w]
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerLost(w, "timeout")
            if not wait([h.conn], timeout=remaining):
                continue
            try:
                msg = h.conn.recv()
            except (EOFError, OSError):
                raise _WorkerLost(w, "eof")
            if msg.get("t") == "injected":
                key = (msg["worker"], msg["step"], msg["point"])
                self._spent.add(key)
                self.events.add(
                    "injected", worker=msg["worker"], step=msg["step"],
                    point=msg["point"], fault=msg["fault"], note=msg.get("note", ""),
                )
                continue
            epoch = msg.get("epoch")
            if epoch is None or epoch < expect_epoch:
                self.events.add("stale_discarded", worker=w, epoch=epoch,
                                expected_epoch=expect_epoch, message=msg.get("t"))
                continue
            if epoch != expect_epoch:
                raise ProtocolError(f"worker {w} 回显未来 epoch {epoch} > {expect_epoch}")
            return msg

    def _await_one(self, w: int, phase: str, expected: str) -> Dict[str, Any]:
        msg = self._recv_one(w, self.comm_timeout)
        if msg.get("t") != expected:
            raise ProtocolError(
                f"worker {w} 在 {phase} 期待 {expected!r}, 收到 {msg.get('t')!r}")
        return msg

    def _await(self, phase: str, expected: str, workers: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        return {w: self._await_one(w, phase, expected) for w in workers}

    # ------------------------------------------------------------------
    # 进程恢复
    # ------------------------------------------------------------------

    def _kill(self, w: int) -> None:
        h = self.handles[w]
        # 先非阻塞排空: 抓住 freeze/kill 前已经发出的 injected 回执与过期应答,
        # 避免“故障确实发生了, 但日志里看不到”。
        while h.conn.poll():
            try:
                msg = h.conn.recv()
            except (EOFError, OSError):
                break
            if msg.get("t") == "injected":
                key = (msg["worker"], msg["step"], msg["point"])
                self._spent.add(key)
                self.events.add("injected", worker=msg["worker"], step=msg["step"],
                                point=msg["point"], fault=msg["fault"],
                                note=msg.get("note", ""), drained=True)
        if h.proc.is_alive():
            h.proc.kill()
        h.proc.join(timeout=1.0)
        try:
            h.conn.close()
        except OSError:
            pass
        self.events.add("killed", worker=w, exitcode=h.proc.exitcode,
                        generation=h.generation)

    def _restart(self, w: int) -> None:
        self._kill(w)
        self._spawn(w)
        self._attempt += 1

    def _sync(self, w: int, state: spec.State, phase: str) -> None:
        """把 worker 对齐到权威状态 (幂等)。

        先尝试直接 ``sync``; 只有在发送失败 (已崩溃) 或等待超时 (已冻结/失联)
        时才重启进程。``sync`` 会清除任何未应用的暂存候选值, 因此它同时也是
        “丢弃崩溃前已准备好的参数”的路径。
        """
        expected = spec.state_hash(state)
        self.events.add("recover", worker=w, phase=phase, attempt=self._attempt)
        for _ in range(self.max_attempts):
            if self._send(w, {"t": "sync", "state": state_to_wire(state)}):
                try:
                    msg = self._await("sync", "synced", [w])[w]
                except _WorkerLost:
                    self.events.add("recover_retry", worker=w, phase=phase,
                                    reason="lost")
                    self._restart(w)
                    continue
                if msg["state_hash"] == expected:
                    self.events.add("recovered", worker=w, phase=phase,
                                    state_hash=expected)
                    return
                self.events.add("recover_retry", worker=w, phase=phase,
                                reason="hash_mismatch")
                self._restart(w)
                continue
            self.events.add("recover_retry", worker=w, phase=phase,
                            reason="send_failed")
            self._restart(w)
        raise ProtocolError(f"worker {w} 反复无法对齐 ({phase})")

    def _verify_replicas(self, state: spec.State, phase: str) -> Dict[int, str]:
        expected = spec.state_hash(state)
        params_expected = spec.params_hash(state)
        hashes: Dict[int, str] = {}
        for w in range(self.case.num_workers):
            for _ in range(self.max_attempts):
                if not self._send(w, {"t": "hash"}):
                    self._sync(w, state, phase)
                    continue
                try:
                    msg = self._await("hash", "hash_ok", [w])[w]
                except _WorkerLost:
                    self._sync(w, state, phase)
                    continue
                if msg["state_hash"] != expected:
                    self.events.add("replica_mismatch", worker=w, phase=phase,
                                    got=msg["state_hash"], expected=expected,
                                    got_params=msg.get("params_hash"),
                                    expected_params=params_expected)
                    self._sync(w, state, phase)
                    continue
                hashes[w] = msg["state_hash"]
                break
            else:
                raise ProtocolError(f"worker {w} 指纹反复不一致 ({phase})")
        return hashes

    # ------------------------------------------------------------------
    # 阶段
    # ------------------------------------------------------------------

    def _prepare_and_collect(self, step: int, before: spec.State):
        """收梯度。任一进程在拿到梯度前丢失 → 恢复它并返回 None (整步重放)。

        梯度对 ``before`` 是确定性的, 重放不会改变结果; 先到的其它 worker
        应答由 epoch 机制丢弃。
        """
        sent = set()
        for w in range(self.case.num_workers):
            if not self._send(w, {"t": "prepare", "step": step,
                                  "state": state_to_wire(before)}):
                self.events.add("replay", step=step, reason="prepare_send_failed",
                                worker=w)
                self._sync(w, before, "prepare")
                # 其它已发出的 prepare 需要作废: 重启后的 epoch 会让它们的应答过期;
                # 未重启的 worker 会保留一条过期应答, 由下一次 prepare 的 epoch 过滤。
                return None
            sent.add(w)
        got: Dict[int, Dict[str, Any]] = {}
        for w in range(self.case.num_workers):
            try:
                got[w] = self._await_one(w, "grads", "grads")
            except _WorkerLost as exc:
                self.events.add("replay", step=step, reason=exc.reason, worker=w)
                self._sync(w, before, "grads")
                return None
        for w, msg in got.items():
            self.events.add("grads_in", step=step, worker=w, finite=msg["finite"],
                            overflow_micro=msg["overflow_micro"])
        return got

    def _stage_phase(
        self, step: int, before: spec.State, reduced: Tuple[float, ...],
        prepared: spec.State,
    ) -> Dict[int, str]:
        """全员暂存候选参数; 返回每个 rank 的 staged 参数指纹。"""
        expected = spec.state_hash(prepared)
        expected_params = spec.params_hash(prepared)
        staged_params: Dict[int, str] = {}
        for w in range(self.case.num_workers):
            for _ in range(self.max_attempts):
                if not self._send(w, {"t": "stage", "step": step, "reduced": reduced}):
                    self.events.add("restage_after_send_failure", worker=w, step=step)
                    self._restage(w, before, reduced, prepared)
                    break
                try:
                    msg = self._await_one(w, "stage", "staged")
                except _WorkerLost:
                    self.events.add("restage_after_loss", worker=w, step=step)
                    self._restage(w, before, reduced, prepared)
                    break
                if msg["staged_hash"] != expected:
                    raise ProtocolError(
                        f"worker {w} 暂存值 {msg['staged_hash']} != 协调者 {expected}")
                staged_params[w] = msg["params_hash"]
                self.events.add("staged", step=step, worker=w,
                                staged_hash=msg["staged_hash"],
                                params_hash=msg["params_hash"])
                break
            else:
                raise ProtocolError(f"worker {w} 反复无法暂存")
            staged_params.setdefault(w, expected_params)
        return staged_params

    def _restage(
        self, w: int, before: spec.State, reduced: Tuple[float, ...],
        prepared: spec.State,
    ) -> None:
        """决策已写 journal; 重启的 rank 回到 before 后重新暂存。"""
        expected = spec.state_hash(prepared)
        for _ in range(self.max_attempts):
            self._sync(w, before, "stage")
            if not self._send(w, {"t": "stage", "step": self._step, "reduced": reduced}):
                continue
            try:
                msg = self._await_one(w, "stage", "staged")
            except _WorkerLost:
                continue
            if msg["staged_hash"] != expected:
                raise ProtocolError(f"worker {w} 重新暂存不一致")
            self.events.add("restaged", step=self._step, worker=w,
                            params_hash=msg["params_hash"])
            return
        raise ProtocolError(f"worker {w} 反复无法暂存")

    def _finish_phase(
        self, step: int, after: spec.State, request: Dict[str, Any],
        reply: str, phase: str, event_kind: str,
    ) -> None:
        """abort / apply 共用: 收到即确定最终状态; 崩溃者直接 sync 到 after。"""
        expected_hash = spec.state_hash(after)
        expected_params = spec.params_hash(after)
        for w in range(self.case.num_workers):
            for _ in range(self.max_attempts):
                if not self._send(w, dict(request, step=step)):
                    self.events.add(phase + "_send_failed", worker=w, step=step)
                    self._sync(w, after, phase + "_send")
                    break
                try:
                    msg = self._await_one(w, phase, reply)
                except _WorkerLost:
                    self.events.add(phase + "_lost", worker=w, step=step)
                    self._sync(w, after, phase)
                    break
                if msg.get("state_hash") != expected_hash:
                    self.events.add("replica_mismatch", worker=w, phase=phase,
                                    got=msg.get("state_hash"),
                                    expected=expected_hash)
                    self._sync(w, after, phase)
                    break
                self.events.add(event_kind, step=step, worker=w,
                                params_hash=msg.get("params_hash", expected_params))
                break
            else:
                raise ProtocolError(f"worker {w} 反复无法完成 {phase}")

    # ------------------------------------------------------------------
    # 一步
    # ------------------------------------------------------------------

    def run(self) -> RunResult:
        self.start()
        try:
            for step in range(len(self.case.shards_by_step)):
                self._run_step(step)
        finally:
            self.close()
        return RunResult(self.state, self.records, self.events.events)

    def _run_step(self, step: int) -> None:
        self._step = step
        self._attempt = 0
        before = self.state
        before_hash = spec.state_hash(before)
        before_params = spec.params_hash(before)
        self.events.add("step_begin", step=step, state_hash=before_hash)

        # 起点核对: “下一步训练从哪组状态开始”的运行时证据
        replicas_before = self._verify_replicas(before, "step_begin")
        self.events.add("step_begin_verified", step=step, state_hash=before_hash,
                        params_hash=before_params, replicas=replicas_before)

        # ---- 1. 收梯度 (故障 → 整步重放) ----
        got = None
        attempts = 0
        while got is None:
            if self._attempt >= self.max_attempts:
                raise ProtocolError(f"step {step} 重放次数超限")
            attempts += 1
            got = self._prepare_and_collect(step, before)

        n = self.case.num_workers
        accs = tuple(got[w]["acc"] for w in range(n))
        finite = tuple(bool(got[w]["finite"]) for w in range(n))
        reduced = combine(accs)

        overflow_at: Optional[Tuple[int, int]] = None
        for w in range(n):
            if not finite[w]:
                overflow_at = (w, got[w]["overflow_micro"])
                break
        group_overflow = overflow_at is not None
        if overflow_at is None and not spec.all_finite(reduced):
            overflow_at = (-1, -1)
            group_overflow = True

        # ---- 2. 算候选 + 写 journal (决策先于任何写入) ----
        prepared = spec.prepared_state(before, reduced, self.case.hyper)
        post, reason = spec.transition(
            before, reduced, self.case.hyper, force_skip=group_overflow,
        )
        skip = reason != "applied"
        assert (not skip) == (spec.state_hash(post) == spec.state_hash(prepared))
        decision = {
            "step": step, "attempt": self._attempt, "reason": reason,
            "skip": skip, "before_hash": before_hash,
            "prepared_hash": spec.state_hash(prepared),
            "post_hash": spec.state_hash(post),
            "overflow_at": overflow_at,
            "reduced_hash": spec.gradient_hash(reduced),
        }
        self.journal.append(decision)
        self.events.add("decided", **decision)

        # ---- 3. 暂存 (所有人先把候选参数准备好) ----
        staged_params = self._stage_phase(step, before, reduced, prepared)
        self.events.add(
            "staged_summary", step=step, skip=skip,
            prepared_params_hash=spec.params_hash(prepared),
            before_params_hash=before_params,
            post_params_hash=spec.params_hash(post),
            staged_params_hashes=staged_params,
        )

        # ---- 4. 宣布并落盘 ----
        if skip:
            self.events.add("announce_skip", step=step,
                            post_hash=spec.state_hash(post))
            self._finish_phase(
                step, post, {"t": "abort", "state": state_to_wire(post)},
                "aborted", "abort", "aborted",
            )
        else:
            self.events.add("announce_apply", step=step,
                            post_hash=spec.state_hash(post))
            self._finish_phase(
                step, prepared, {"t": "apply"}, "applied_ok", "apply", "applied",
            )

        self.state = post
        after_hash = spec.state_hash(post)
        after_params = spec.params_hash(post)
        replicas_after = self._verify_replicas(post, "step_end")
        self.events.add("step_done", step=step, reason=reason, skip=skip,
                        state_hash=after_hash, params_hash=after_params,
                        attempts=attempts, replicas=replicas_after)

        self.records.append(StepRecord(
            step=step, reason=reason, skip=skip, attempts=attempts,
            state_before=before, state_after=post,
            state_before_hash=before_hash, state_after_hash=after_hash,
            prepared_hash=spec.state_hash(prepared),
            prepared_params_hash=spec.params_hash(prepared),
            before_params_hash=before_params, after_params_hash=after_params,
            overflow_at=overflow_at, reduced=reduced,
            reduced_hash=spec.gradient_hash(reduced),
            accs=accs, finite=finite,
            staged_params_hashes=staged_params,
            replica_hashes_after=replicas_after,
        ))


def run_parallel(case: Case, plan: Optional[FaultPlan] = None, **kwargs) -> RunResult:
    return Coordinator(case, plan=plan, **kwargs).run()
