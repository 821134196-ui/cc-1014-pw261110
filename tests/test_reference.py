"""单进程基准与数值原语的单元测试。"""

import math
import struct
import unittest

from sim import spec
from sim._math import FP16_MAX, combine, fingerprint, to_fp16
from sim.scenario import build_case, baseline_reports, _normal_micro_batch, _poison_micro_batch


class Fp16SemanticsTest(unittest.TestCase):
    def test_rounding_and_saturation(self):
        self.assertEqual(to_fp16(1.0), 1.0)
        self.assertEqual(to_fp16(FP16_MAX), FP16_MAX)
        self.assertEqual(to_fp16(70000.0), math.inf)
        self.assertEqual(to_fp16(-70000.0), -math.inf)
        self.assertTrue(math.isnan(to_fp16(float("nan"))))

    def test_inf_times_zero_is_nan(self):
        # 真实混合精度里最典型的坑: 被跳过的分支仍会算出 0 * inf
        self.assertTrue(math.isnan(spec.fp16_mul(math.inf, 0.0)))

    def test_inf_plus_neg_inf_is_nan(self):
        self.assertTrue(math.isnan(spec.fp16_add(math.inf, -math.inf)))

    def test_overflow_saturates_at_65520_boundary(self):
        # struct 在 65520 处抛 OverflowError; 语义上必须饱和成 inf 而不是 65504
        self.assertEqual(to_fp16(65519.0), 65504.0)
        self.assertEqual(to_fp16(65520.0), math.inf)


class HashTest(unittest.TestCase):
    def test_fingerprint_distinguishes_inf_and_nan(self):
        a = fingerprint("x", (1.0, math.inf))
        b = fingerprint("x", (1.0, -math.inf))
        c = fingerprint("x", (1.0, math.nan))
        self.assertEqual(len({a, b, c}), 3)

    def test_fingerprint_normalises_negative_zero(self):
        self.assertEqual(fingerprint("x", (0.0,)), fingerprint("x", (-0.0,)))

    def test_fingerprint_independent_of_hash_seed(self):
        # 进程间稳定: 同值同指纹 (FNV-1a, 不用内置 hash)
        self.assertEqual(fingerprint("state.v1", (1.0, 2.0)),
                         fingerprint("state.v1", (1.0, 2.0)))

    def test_fingerprint_order_sensitive(self):
        self.assertNotEqual(fingerprint("x", (1.0, 2.0)),
                            fingerprint("x", (2.0, 1.0)))


class TransitionTest(unittest.TestCase):
    def setUp(self):
        self.case = build_case()
        self.hyper = self.case.hyper

    def test_skip_keeps_params_and_clears_grad_acc(self):
        s = self.case.state0
        reduced = (0.25,) * len(s.params)
        after = spec.transition(s, reduced, self.hyper, force_skip=True)[0]
        self.assertEqual(after.params, s.params)
        self.assertEqual(after.accum_sq, s.accum_sq)
        self.assertEqual(after.grad_acc, (0.0,) * len(s.params))
        self.assertEqual(after.loss_scale, s.loss_scale / 2.0)
        self.assertEqual(after.accum_count, 0)
        self.assertEqual(after.good_updates, 0)
        self.assertEqual(after.skipped, s.skipped + 1)
        self.assertEqual(after.updates, s.updates)

    def test_group_veto_overrides_finite_reduced_gradient(self):
        # 即使协调者手里的归约梯度全有限, 只要有人报溢出就必须跳
        s = self.case.state0
        reduced = (0.0,) * len(s.params)
        after, reason = spec.transition(s, reduced, self.hyper, force_skip=True)
        self.assertEqual(reason, "worker_reported_overflow")
        self.assertEqual(after.params, s.params)

    def test_skip_scale_floor(self):
        s = spec.State(
            params=self.case.state0.params,
            grad_acc=(0.0,) * len(self.case.state0.params),
            accum_sq=(0.0,) * len(self.case.state0.params),
            loss_scale=self.hyper.min_scale,
            accum_count=0, good_updates=0, skipped=0, updates=0,
        )
        after = spec.skipped_state(s, self.hyper)
        self.assertEqual(after.loss_scale, self.hyper.min_scale)

    def test_grad_acc_accumulates_without_update_before_accumulation_steps(self):
        s = self.case.state0
        reduced = (1.0,) * len(s.params)
        after, reason = spec.transition(s, reduced, self.hyper)
        self.assertEqual(reason, "applied")
        self.assertEqual(after.params, s.params)  # accum_count=1 < 2
        self.assertEqual(after.grad_acc, reduced)
        self.assertEqual(after.accum_count, 1)

    def test_update_happens_and_resets_accumulator(self):
        s = self.case.state0
        reduced = (2.0,) * len(s.params)
        s1, _ = spec.transition(s, reduced, self.hyper)
        s2, reason = spec.transition(s1, reduced, self.hyper)
        self.assertEqual(reason, "applied")
        self.assertEqual(s2.accum_count, 0)
        self.assertEqual(s2.grad_acc, (0.0,) * len(s.params))
        self.assertEqual(s2.updates, 1)
        self.assertNotEqual(s2.params, s.params)


class ScenarioTest(unittest.TestCase):
    def test_baseline_is_deterministic(self):
        case = build_case()
        a = baseline_reports(case)
        b = baseline_reports(case)
        self.assertEqual([r.state_after_hash for r in a],
                         [r.state_after_hash for r in b])

    def test_overflow_occurs_at_last_micro_batch(self):
        case = build_case()
        base = baseline_reports(case)
        rec = base[case.overflow_step]
        self.assertTrue(rec.skip)
        self.assertEqual(rec.reason, "worker_reported_overflow")
        self.assertEqual(rec.overflow_at, (case.overflow_worker, case.overflow_micro))
        worker_shard = case.shards_by_step[case.overflow_step][case.overflow_worker]
        self.assertEqual(rec.overflow_at[1], len(worker_shard) - 1)

    def test_other_workers_are_finite_at_overflow_step(self):
        case = build_case()
        base = baseline_reports(case)
        rec = base[case.overflow_step]
        # 逐 worker 直接复算, 确认只有溢出的那个 rank 本地非有限
        for w, shard in enumerate(case.shards_by_step[case.overflow_step]):
            acc, bad = spec.compute_worker_gradients(
                case.dims, rec.state_before, shard)
            if w == case.overflow_worker:
                self.assertIsNotNone(bad)
            else:
                self.assertIsNone(bad)
                self.assertTrue(spec.all_finite(acc))

    def test_overflow_location_follows_data_not_a_hardcoded_index(self):
        # 把毒样本放到第 0 个 micro-batch, 溢出点必须随之改变
        case = build_case()
        shards = [list(s) for s in case.shards_by_step[case.overflow_step]]
        w = case.overflow_worker
        poison = shards[w][-1]
        shards[w] = [poison] + shards[w][:-1]
        report = spec.run_step(case.dims, baseline_reports(case)[case.overflow_step].state_before,
                               case.hyper, shards, step=case.overflow_step)
        self.assertEqual(report.overflow_at, (w, 0))

    def test_reduction_order_is_worker_index_order(self):
        case = build_case()
        base = baseline_reports(case)
        rec = base[0]
        accs = [spec.compute_worker_gradients(case.dims, rec.state_before, s)[0]
                for s in case.shards_by_step[0]]
        self.assertEqual(combine(accs), rec.reduced_grad)


if __name__ == "__main__":
    unittest.main()
