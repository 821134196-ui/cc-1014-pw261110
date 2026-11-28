"""多进程步进器测试: 与单进程基准逐位对齐、整组原子跳步、故障注入。

所有断言都走 :mod:`sim.verify`, 而不是相信被测试代码自己的日志。
"""

import os
import unittest

from sim import spec
from sim.coordinator import run_parallel
from sim.protocol import FaultPlan, FaultPoint
from sim.scenario import build_case, baseline_reports
from sim.verify import (
    assert_exactly_one_fault_per_key,
    assert_faults_injected,
    assert_group_skip_is_atomic,
    assert_matches_baseline,
    assert_next_step_starts_from_skip_state,
    assert_replicas_consistent,
)


COMM = 6.0


def run(case, plan=None):
    return run_parallel(case, plan=plan, comm_timeout=COMM)


class NoFaultTest(unittest.TestCase):
    def test_parallel_matches_single_process_baseline(self):
        case = build_case()
        result = run(case)
        assert_matches_baseline(case, result)
        assert_replicas_consistent(result)

    def test_overflow_step_is_skipped_atomically(self):
        case = build_case()
        result = run(case)
        assert_group_skip_is_atomic(case, result, case.overflow_step)
        assert_next_step_starts_from_skip_state(case, result, case.overflow_step)

    def test_skip_updates_scaler_state(self):
        case = build_case()
        result = run(case)
        before = result.steps[case.overflow_step].state_before_hash
        after = result.steps[case.overflow_step].state_after_hash
        self.assertNotEqual(before, after)  # scale/counters 变了
        state = result.steps[case.overflow_step]
        self.assertEqual(state.after_params_hash, state.before_params_hash)

    def test_five_worker_group(self):
        case = build_case(num_workers=5)
        result = run(case)
        assert_matches_baseline(case, result)
        assert_group_skip_is_atomic(case, result, case.overflow_step)


class FaultBeforeAnnounceTest(unittest.TestCase):
    """宣布跳步 **前** 故障: 故障进程崩溃/冻结, 整步重放。"""

    def check(self, plan, expected):
        case = build_case()
        result = run(case, plan)
        assert_matches_baseline(case, result)
        assert_group_skip_is_atomic(case, result, case.overflow_step)
        assert_next_step_starts_from_skip_state(case, result, case.overflow_step)
        assert_faults_injected(result, expected)
        assert_exactly_one_fault_per_key(result)

    def test_crash_after_grads(self):
        self.check(FaultPlan().add(0, 1, FaultPoint.AFTER_GRADS, "crash"),
                   [(0, 1, "after_grads", "crash")])

    def test_freeze_after_grads(self):
        self.check(FaultPlan().add(2, 1, FaultPoint.AFTER_GRADS, "freeze"),
                   [(2, 1, "after_grads", "freeze")])

    def test_crash_on_overflowing_worker(self):
        # 溢出的那个 rank 还没把梯度交出去就崩溃
        case_worker = build_case().overflow_worker
        self.check(FaultPlan().add(case_worker, 1, FaultPoint.AFTER_GRADS, "crash"),
                   [(case_worker, 1, "after_grads", "crash")])


class FaultAfterAnnounceTest(unittest.TestCase):
    """宣布跳步 **后** 故障: 决策已记账, 恢复进程必须落到权威跳步状态。"""

    def check(self, plan, expected):
        case = build_case()
        result = run(case, plan)
        assert_matches_baseline(case, result)
        assert_group_skip_is_atomic(case, result, case.overflow_step)
        assert_next_step_starts_from_skip_state(case, result, case.overflow_step)
        assert_faults_injected(result, expected)
        assert_exactly_one_fault_per_key(result)
        # 宣布之后仍必须 0 次 apply 广播
        applied_events = [e for e in result.events
                          if e["kind"] == "applied" and e.get("step") == 1]
        self.assertEqual(applied_events, [])

    def test_crash_after_announce_on_finite_worker(self):
        self.check(FaultPlan().add(0, 1, FaultPoint.AFTER_ANNOUNCE, "crash"),
                   [(0, 1, "after_announce", "crash")])

    def test_freeze_after_announce(self):
        self.check(FaultPlan().add(1, 1, FaultPoint.AFTER_ANNOUNCE, "freeze"),
                   [(1, 1, "after_announce", "freeze")])

    def test_crash_after_announce_on_overflowing_worker(self):
        worker = build_case().overflow_worker
        self.check(FaultPlan().add(worker, 1, FaultPoint.AFTER_ANNOUNCE, "crash"),
                   [(worker, 1, "after_announce", "crash")])


class FaultBeforeAndAfterAnnounceTest(unittest.TestCase):
    """同一个跳步步上, 宣布前后各注入一次进程故障。"""

    def check(self, plan, expected):
        case = build_case()
        result = run(case, plan)
        assert_matches_baseline(case, result)
        assert_group_skip_is_atomic(case, result, case.overflow_step)
        assert_next_step_starts_from_skip_state(case, result, case.overflow_step)
        assert_faults_injected(result, expected)
        assert_exactly_one_fault_per_key(result)
        # 两个故障确实是两个不同进程
        workers = {e["worker"] for e in result.events if e["kind"] == "injected"}
        self.assertEqual(len(workers), 2)
        inj = [e for e in result.events if e["kind"] == "injected"]
        self.assertTrue(any(e["point"] == "after_grads" for e in inj))
        self.assertTrue(any(e["point"] == "after_announce" for e in inj))

    def test_crash_pre_and_post(self):
        self.check(
            FaultPlan()
            .add(0, 1, FaultPoint.AFTER_GRADS, "crash", "宣布前")
            .add(2, 1, FaultPoint.AFTER_ANNOUNCE, "crash", "宣布后"),
            [(0, 1, "after_grads", "crash"), (2, 1, "after_announce", "crash")],
        )

    def test_freeze_pre_and_crash_post(self):
        self.check(
            FaultPlan()
            .add(1, 1, FaultPoint.AFTER_GRADS, "freeze", "宣布前")
            .add(0, 1, FaultPoint.AFTER_ANNOUNCE, "crash", "宣布后"),
            [(1, 1, "after_grads", "freeze"), (0, 1, "after_announce", "crash")],
        )

    def test_crash_post_then_freeze_pre_on_other_ranks(self):
        self.check(
            FaultPlan()
            .add(2, 1, FaultPoint.AFTER_GRADS, "crash")
            .add(1, 1, FaultPoint.AFTER_ANNOUNCE, "freeze"),
            [(2, 1, "after_grads", "crash"), (1, 1, "after_announce", "freeze")],
        )


class FaultOnApplyStepsTest(unittest.TestCase):
    """非溢出步的提交路径也要能在任意点崩溃/冻结后保持正确。"""

    def check(self, plan, expected, target_step):
        case = build_case()
        result = run(case, plan)
        assert_matches_baseline(case, result)
        assert_replicas_consistent(result)
        assert_faults_injected(result, expected)
        assert_exactly_one_fault_per_key(result)
        self.assertFalse(result.steps[target_step].skip)

    def test_crash_after_stage(self):
        self.check(FaultPlan().add(1, 0, FaultPoint.AFTER_STAGE, "crash"),
                   [(1, 0, "after_stage", "crash")], target_step=0)

    def test_crash_after_apply(self):
        self.check(FaultPlan().add(1, 0, FaultPoint.AFTER_APPLY, "crash"),
                   [(1, 0, "after_apply", "crash")], target_step=0)

    def test_freeze_after_apply_on_update_step(self):
        self.check(FaultPlan().add(2, 3, FaultPoint.AFTER_APPLY, "freeze"),
                   [(2, 3, "after_apply", "freeze")], target_step=3)

    def test_crash_after_announce(self):
        self.check(FaultPlan().add(0, 0, FaultPoint.AFTER_ANNOUNCE, "crash"),
                   [(0, 0, "after_announce", "crash")], target_step=0)


class StateSourceTest(unittest.TestCase):
    """“下一步训练从哪组状态开始”必须由单进程基准核对。"""

    def test_every_step_starts_from_baseline_state(self):
        case = build_case()
        base = baseline_reports(case)
        result = run(case, FaultPlan()
                     .add(0, 1, FaultPoint.AFTER_GRADS, "crash")
                     .add(2, 1, FaultPoint.AFTER_ANNOUNCE, "crash"))
        for rec, b in zip(result.steps, base):
            self.assertEqual(rec.state_before_hash, b.state_before_hash,
                             f"step {rec.step} 起点错误")
            self.assertEqual(rec.state_before_hash, spec.state_hash(b.state_before))

    def test_step_after_skip_does_not_reuse_stale_scale(self):
        case = build_case()
        result = run(case)
        base = baseline_reports(case)
        post_skip = result.steps[case.overflow_step + 1]
        self.assertEqual(post_skip.state_before_hash,
                         base[case.overflow_step].state_after_hash)
        self.assertEqual(
            spec.state_hash(base[case.overflow_step].state_after),
            post_skip.state_before_hash)


class StagingIsNotWritingTest(unittest.TestCase):
    """直接卡在“暂存”与“宣布”之间: 暂存候选参数不能改动任何副本。"""

    def _coord_at_step(self, case):
        """建协调者并对齐到溢出步的起点状态 (来自单进程基准)。"""
        from sim.coordinator import Coordinator

        before = baseline_reports(case)[case.overflow_step].state_before
        coord = Coordinator(case, comm_timeout=COMM)
        coord.state = before
        coord.start()
        coord._step = case.overflow_step
        coord._attempt = 0
        return coord, before

    def _raw_hashes(self, coord):
        """直接问每个 rank 要指纹, **不做任何自动恢复** —— 用于抓违规。"""
        out = {}
        for w in range(coord.case.num_workers):
            self.assertTrue(coord._send(w, {"t": "hash"}))
            out[w] = coord._await_one(w, "hash", "hash_ok")["state_hash"]
        return out

    def test_stage_leaves_every_replica_on_pre_state(self):
        from sim._math import combine

        case = build_case()
        coord, before = self._coord_at_step(case)
        try:
            step = case.overflow_step
            got = coord._prepare_and_collect(step, before)
            self.assertIsNotNone(got)
            reduced = combine(tuple(got[w]["acc"] for w in range(case.num_workers)))
            prepared = spec.prepared_state(before, reduced, case.hyper)
            staged = coord._stage_phase(step, before, reduced, prepared)

            # 每个 rank 都准备了同一份“与当前参数不同”的候选值
            self.assertEqual(set(staged.values()), {spec.params_hash(prepared)})
            self.assertNotEqual(spec.params_hash(prepared), spec.params_hash(before))

            # 但此刻所有副本仍必须等于 pre 状态 —— 暂存绝不能是写入
            hashes = self._raw_hashes(coord)
            self.assertEqual(set(hashes.values()), {spec.state_hash(before)})
            self.assertNotIn(spec.state_hash(prepared), hashes.values())
        finally:
            coord.close()

    def test_abort_discards_staged_candidates(self):
        from sim.worker import state_to_wire
        from sim._math import combine

        case = build_case()
        coord, before = self._coord_at_step(case)
        try:
            step = case.overflow_step
            got = coord._prepare_and_collect(step, before)
            reduced = combine(tuple(got[w]["acc"] for w in range(case.num_workers)))
            prepared = spec.prepared_state(before, reduced, case.hyper)
            coord._stage_phase(step, before, reduced, prepared)

            post = spec.skipped_state(before, case.hyper)
            coord._finish_phase(
                step, post,
                {"t": "abort", "state": state_to_wire(post)},
                "aborted", "abort", "aborted",
            )
            hashes = coord._verify_replicas(post, "post_abort")
            self.assertEqual(set(hashes.values()), {spec.state_hash(post)})
            self.assertEqual(spec.params_hash(post), spec.params_hash(before))
            self.assertNotEqual(spec.params_hash(post), spec.params_hash(prepared))
        finally:
            coord.close()


class ProtocolSafetyTest(unittest.TestCase):
    def test_no_apply_broadcast_after_skip_decision(self):
        case = build_case()
        result = run(case)
        step = case.overflow_step
        seq = [e for e in result.events
               if e.get("step") == step and e["kind"] in
               ("announce_skip", "announce_apply", "staged", "aborted", "applied")]
        kinds = [e["kind"] for e in seq]
        self.assertIn("announce_skip", kinds)
        self.assertNotIn("announce_apply", kinds)
        self.assertNotIn("applied", kinds)

    def test_journal_records_decision_before_broadcast(self):
        # 结构化地验证: 每个 decided 事件都先于该步的 announce_*
        case = build_case()
        result = run(case)
        for step in range(len(case.shards_by_step)):
            decided = [e["seq"] for e in result.events
                       if e["kind"] == "decided" and e.get("step") == step]
            announce = [e["seq"] for e in result.events
                        if e["kind"] in ("announce_skip", "announce_apply")
                        and e.get("step") == step]
            self.assertTrue(decided and announce)
            self.assertLess(decided[0], announce[0])


if __name__ == "__main__":
    unittest.main()
