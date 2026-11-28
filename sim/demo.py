#!/usr/bin/env python3
"""演示: 混合精度步进 + 整组原子跳步 + 宣布前后各注入一次进程故障。

用法::

    python3 -m sim.demo                       # 默认: 崩溃(前) + 崩溃(后)
    python3 -m sim.demo --fault freeze-pre    # 冻结(前) + 崩溃(后)
    python3 -m sim.demo --workers 5 --steps 6
    python3 -m sim.demo --no-fault            # 只跑基线对照
    python3 -m sim.demo --json                # 机器可读输出

退出码: 0 = 与单进程基准逐位一致; 1 = 不一致 (会打印差异)。
"""

from __future__ import annotations

import argparse
import json
import sys

from .coordinator import run_parallel
from .protocol import FaultPlan, FaultPoint
from .scenario import baseline_reports, build_case


FAULT_PLANS = {
    "crash-pre-post": lambda: (
        FaultPlan()
        .add(0, 1, FaultPoint.AFTER_GRADS, "crash", "宣布跳步之前")
        .add(2, 1, FaultPoint.AFTER_ANNOUNCE, "crash", "宣布跳步之后")
    ),
    "freeze-pre-crash-post": lambda: (
        FaultPlan()
        .add(0, 1, FaultPoint.AFTER_GRADS, "freeze", "宣布跳步之前")
        .add(2, 1, FaultPoint.AFTER_ANNOUNCE, "crash", "宣布跳步之后")
    ),
    "crash-post-freeze-pre": lambda: (
        FaultPlan()
        .add(1, 1, FaultPoint.AFTER_GRADS, "freeze", "宣布跳步之前")
        .add(0, 1, FaultPoint.AFTER_ANNOUNCE, "crash", "宣布跳步之后")
    ),
    "crash-pre": lambda: FaultPlan().add(0, 1, FaultPoint.AFTER_GRADS, "crash"),
    "crash-post": lambda: FaultPlan().add(1, 1, FaultPoint.AFTER_ANNOUNCE, "crash"),
}


def build_plan(name: str, workers: int, overflow_step: int) -> FaultPlan:
    # 模板里的 0/1/2 与 worker 数无关; 若 worker 更少, 映射到 0 / last
    plan = FAULT_PLANS[name]()
    remapped = FaultPlan()
    for (w, step, point), act in plan.actions.items():
        if step != 1:
            continue
        tw = min(w, workers - 1)
        remapped.add(tw, overflow_step, point, act.kind, act.note)
    return remapped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--overflow-step", type=int, default=1)
    ap.add_argument("--fault", choices=sorted(FAULT_PLANS), default="crash-pre-post")
    ap.add_argument("--no-fault", action="store_true")
    ap.add_argument("--comm-timeout", type=float, default=8.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    case = build_case(num_workers=args.workers, steps=args.steps,
                      overflow_step=args.overflow_step)
    baseline = baseline_reports(case)
    plan = None if args.no_fault else build_plan(
        args.fault, args.workers, args.overflow_step)
    result = run_parallel(case, plan=plan, comm_timeout=args.comm_timeout)

    if args.json:
        print(json.dumps({
            "baseline": [r.state_after_hash for r in baseline],
            "parallel": [r.state_after_hash for r in result.steps],
            "match": result.final_hash == baseline[-1].state_after_hash,
            "faults": plan.describe() if plan else [],
            "injected": [(e["worker"], e["step"], e["point"], e["fault"])
                         for e in result.events if e["kind"] == "injected"],
            "steps": [
                {
                    "step": r.step, "reason": r.reason, "skip": r.skip,
                    "before": r.state_before_hash, "after": r.state_after_hash,
                    "prepared_params": r.prepared_params_hash,
                    "before_params": r.before_params_hash,
                    "after_params": r.after_params_hash,
                    "staged": {str(k): v for k, v in r.staged_params_hashes.items()},
                    "overflow_at": r.overflow_at,
                }
                for r in result.steps
            ],
        }, indent=2, ensure_ascii=False))
        return 0 if result.final_hash == baseline[-1].state_after_hash else 1

    print("=" * 78)
    print(f"混合精度步进模拟器  |  worker={args.workers} 步数={args.steps} "
          f"溢出步={args.overflow_step}")
    if plan:
        print("故障计划:")
        for d in plan.describe():
            print(f"  worker {d['worker']} step {d['step']} @ {d['point']}: "
                  f"{d['kind']}  ({d['note']})")
    else:
        print("故障计划: 无")
    print("=" * 78)

    print(f"\n{'步':>2}  {'决策':<26} {'参数变化':<10} {'起点指纹':<18} {'终点指纹':<18}")
    print("-" * 78)
    for rec, base in zip(result.steps, baseline):
        changed = "是" if rec.after_params_hash != rec.before_params_hash else "否"
        mark = "" if rec.state_after_hash == base.state_after_hash else "  <-- 不一致!"
        print(f"{rec.step:>2}  {rec.reason:<26} {changed:<10} "
              f"{rec.state_before_hash:<18} {rec.state_after_hash:<18}{mark}")

    skip = result.steps[args.overflow_step]
    print("\n溢出步详情")
    print("-" * 78)
    print(f"溢出位置       : worker {skip.overflow_at[0]}, "
          f"micro-batch {skip.overflow_at[1]} (最后一个小批次)")
    print(f"跳步前参数指纹 : {skip.before_params_hash}")
    print(f"各 rank 已准备 : {sorted(set(skip.staged_params_hashes.values()))}")
    same_params = skip.prepared_params_hash == skip.before_params_hash
    print(f"准备写入的参数 : {skip.prepared_params_hash}  "
          f"({'与当前参数相同' if same_params else '与当前参数不同'}; "
          f"该 micro-step 若只累计梯度, 参数本就不变)")
    print(f"候选状态指纹   : {skip.prepared_hash}  "
          f"(应被丢弃; 若应用, grad_acc/scale 会与跳步后不同)")
    print(f"跳步后参数指纹 : {skip.after_params_hash}  "
          f"{'未写入 ✓' if skip.after_params_hash == skip.before_params_hash else '被写入 ✗!'}")
    print(f"loss_scale     : {skip.state_before.loss_scale} -> "
          f"{skip.state_after.loss_scale}  (减半)")
    print(f"grad_acc 清零  : {skip.state_after.grad_acc == (0.0,) * len(skip.state_after.grad_acc)}")
    print(f"该步广播       : "
          f"{sorted({e['kind'] for e in result.events if e.get('step') == args.overflow_step and e['kind'].startswith('announce')})}")

    injected = [(e["worker"], e["step"], e["point"], e["fault"])
                for e in result.events if e["kind"] == "injected"]
    print("\n实际注入的故障")
    print("-" * 78)
    for w, s, p, f in injected:
        print(f"  worker {w}  step {s}  @ {p:<15} {f}")
    if not injected:
        print("  (无)")

    nxt = args.overflow_step + 1
    if nxt < len(result.steps):
        print(f"\n下一步 ({nxt}) 的起点")
        print("-" * 78)
        print(f"并行实现 : {result.steps[nxt].state_before_hash}")
        print(f"单进程基准: {baseline[nxt].state_before_hash}")
        print(f"结论     : "
              f"{'一致，跳步后从正确状态继续 ✓' if result.steps[nxt].state_before_hash == baseline[nxt].state_before_hash else '不一致 ✗'}")

    match = result.final_hash == baseline[-1].state_after_hash
    print("\n" + "=" * 78)
    print(f"最终状态  并行={result.final_hash}  基准={baseline[-1].state_after_hash}")
    print(f"总体结论  {'与单进程基准逐位一致 ✓' if match else '存在差异 ✗'}")
    print("=" * 78)
    return 0 if match else 1


if __name__ == "__main__":
    sys.exit(main())
