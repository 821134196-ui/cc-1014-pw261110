"""本地训练模拟器：混合精度步进 + 整组原子跳步。

三种用法:

* 单进程数值基准（纯函数, 逐位确定）::

      from sim import build_case, baseline_reports
      case = build_case()
      reports = baseline_reports(case)

* 多进程步进 + 故障注入::

      from sim.coordinator import run_parallel
      from sim.protocol import FaultPlan, FaultPoint
      plan = (FaultPlan()
              .add(0, 1, FaultPoint.AFTER_GRADS, "crash")     # 宣布前
              .add(2, 1, FaultPoint.AFTER_ANNOUNCE, "crash")) # 宣布后
      result = run_parallel(case, plan=plan)

* 命令行演示: ``python3 -m sim.demo``
"""

from .spec import (
    DEFAULT_DIMS,
    Dims,
    Hyper,
    MicroBatch,
    Shard,
    State,
    StepReport,
    all_finite,
    accumulate_local,
    combine,
    compute_worker_gradients,
    fingerprint,
    gradient_hash,
    init_state,
    params_hash,
    prepared_state,
    run_sequence,
    run_step,
    sample_gradients,
    skipped_state,
    state_hash,
    state_summary,
    transition,
)
from .scenario import Case, baseline_reports, baseline_trajectory, build_case

__all__ = [
    "DEFAULT_DIMS",
    "Case",
    "Dims",
    "Hyper",
    "MicroBatch",
    "Shard",
    "State",
    "StepReport",
    "accumulate_local",
    "all_finite",
    "baseline_reports",
    "baseline_trajectory",
    "build_case",
    "combine",
    "compute_worker_gradients",
    "fingerprint",
    "gradient_hash",
    "init_state",
    "params_hash",
    "prepared_state",
    "run_sequence",
    "run_step",
    "sample_gradients",
    "skipped_state",
    "state_hash",
    "state_summary",
    "transition",
]
