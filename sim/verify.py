"""对子进程做过的事提供“可断言”的检查工具。

这些检查全部基于单进程基准 (:mod:`sim.spec` / :mod:`sim.scenario`), 不依赖
多进程实现自身的日志口径, 因此能独立发现“状态被错误写入”。
"""

from __future__ import annotations

from typing import List

from . import spec
from .scenario import Case, baseline_reports
from .coordinator import RunResult


def run_baseline(case: Case):
    return baseline_reports(case)


def assert_matches_baseline(case: Case, result: RunResult) -> None:
    baseline = baseline_reports(case)
    assert len(result.steps) == len(baseline), "步数不一致"
    for rec, base in zip(result.steps, baseline):
        assert rec.state_before_hash == base.state_before_hash, (
            f"step {rec.step}: 起点状态与基准不同 "
            f"{rec.state_before_hash} != {base.state_before_hash}")
        assert rec.state_after_hash == base.state_after_hash, (
            f"step {rec.step}: 终点状态与基准不同 "
            f"{rec.state_after_hash} != {base.state_after_hash}")
        assert rec.reason == base.reason, f"step {rec.step}: 决策原因不同"
        assert rec.skip == base.skip
        assert rec.reduced_hash == base.grad_hash, "归约梯度与基准不同"


def assert_replicas_consistent(result: RunResult) -> None:
    for rec in result.steps:
        for w, h in rec.replica_hashes_after.items():
            assert h == rec.state_after_hash, (
                f"step {rec.step}: worker {w} 副本 {h} != 协调者 {rec.state_after_hash}")


def skip_events(result: RunResult, step: int) -> List[dict]:
    return [e for e in result.events
            if e["kind"] in ("decided", "staged_summary", "announce_skip",
                             "announce_apply", "injected", "aborted", "applied")
            and e.get("step") == step]


def assert_group_skip_is_atomic(case: Case, result: RunResult, step: int) -> None:
    """溢出步的核心不变式:

    1. 该步被判定为 skip, 且原因是 worker 报溢出;
    2. 三个 rank 都 **准备了** 候选参数 (staged_params_hashes 全等且等于 would-be);
    3. 但落盘后的参数与跳过前 **完全相同** (没人把准备好的参数写进去);
    4. 协调者只广播了 abort, 从未在该步发过 apply。
    """
    rec = result.steps[step]
    assert rec.skip, f"step {step} 应该跳步"
    assert rec.reason == "worker_reported_overflow", rec.reason
    assert rec.overflow_at is not None
    assert rec.overflow_at[0] == case.overflow_worker
    assert rec.overflow_at[1] == case.overflow_micro, (
        "溢出应出现在最后一个小批次")

    # 所有 rank 都算出了同一个候选值, 且该候选值确实不同于当前参数
    stored = set(rec.staged_params_hashes.values())
    assert len(rec.staged_params_hashes) == case.num_workers
    assert stored == {rec.prepared_params_hash}, (
        f"各 rank 暂存的候选参数不一致: {rec.staged_params_hashes}")
    assert rec.prepared_params_hash != rec.before_params_hash, (
        "测试构造有误: 候选参数应与当前参数不同")

    # 最终没有写入: 参数不变
    assert rec.after_params_hash == rec.before_params_hash, (
        "跳步却写入了参数! 说明其他进程准备好的参数被落盘")

    kinds = [e["kind"] for e in skip_events(result, step)]
    assert "announce_skip" in kinds
    assert "announce_apply" not in kinds, "跳步步不应广播 apply"
    assert rec.state_after_hash == spec.state_hash(
        spec.skipped_state(rec_state_before(case, result, step), case.hyper))


def rec_state_before(case: Case, result: RunResult, step: int) -> spec.State:
    """取该步开始前的权威状态 (来自基准)。"""
    base = baseline_reports(case)
    return base[step].state_before


def assert_next_step_starts_from_skip_state(case: Case, result: RunResult, step: int) -> None:
    """用单进程基准核对下一步从哪组状态开始。

    * 下一步起点 == 基准在该步开始前的状态;
    * 若基准的下一步也是非跳步, 其 ``grad_acc`` 必须从 0 开始 (旧 scale 下的
      累加梯度不能在跳步后残留)。
    """
    base = baseline_reports(case)
    nxt = step + 1
    assert nxt < len(result.steps)
    expected = base[nxt].state_before
    got = result.steps[nxt].state_before_hash
    assert got == spec.state_hash(expected), (
        f"step {nxt} 的起点 {got} != 基准 {spec.state_hash(expected)}")
    # 跳步后 grad_acc 已清零
    assert expected.grad_acc == (0.0,) * len(expected.grad_acc)
    # scale 已减半
    assert expected.loss_scale == max(base[step].state_before.loss_scale / 2.0,
                                      case.hyper.min_scale)
    # 参数未变
    assert expected.params == base[step].state_before.params


def assert_faults_injected(result: RunResult, expected: List[tuple]) -> None:
    got = sorted((e["worker"], e["step"], e["point"], e["fault"])
                 for e in result.events if e["kind"] == "injected")
    assert got == sorted(expected), f"故障注入记录不符: {got} != {sorted(expected)}"


def assert_exactly_one_fault_per_key(result: RunResult) -> None:
    keys = [(e["worker"], e["step"], e["point"])
            for e in result.events if e["kind"] == "injected"]
    assert len(keys) == len(set(keys)), f"同一故障点被重复触发: {keys}"
