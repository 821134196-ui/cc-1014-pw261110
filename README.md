# 本地训练模拟器：混合精度步进与整组原子跳步

纯 Python 标准库实现（无 numpy、无 GPU），用于复现并验证以下问题：

> 数据并行训练里，某个 rank 的 fp16 梯度溢出时，**整组必须一起跳过更新**，
> 绝不能把其他 rank 已经算好的参数写进去；同时 loss scale 与跨步累计梯度
> 也必须一起处理。

本仓库用真实的多个操作系统进程（`multiprocessing`，`fork`）模拟 rank，
用脚本化的进程崩溃 / 冻结（`SIGSTOP`）模拟故障，并用一个**单进程、纯函数、
逐位确定**的数值基准来核对每一步的起点和终点状态。

## 快速开始

```bash
python3 -m sim.demo                    # 默认：崩溃(宣布前) + 崩溃(宣布后)
python3 -m sim.demo --no-fault         # 只做基准对照
python3 -m sim.demo --fault freeze-pre-crash-post
python3 -m sim.demo --workers 5 --steps 6 --overflow-step 2 --json
python3 -m unittest discover -s tests -v
```

退出码 0 表示与单进程基准逐位一致。

## 数值语义（`sim/spec.py`）

* **master 权重 / Adagrad 二阶累计**：fp32 精度保存；**计算副本**每步由 master
  权重转成 fp16，前向/反向都在 fp16 上做。
* **loss scaling**：反向时把 `loss * S` 折进上游梯度，梯度因此按 `S` 放大；
  `|g| * S > 65504` 时按 IEEE 语义饱和为 `inf`（`inf * 0 → nan` 也如实模拟）。
* **检测点**：每个 micro-batch 反向累加之后检查一次本地累加器（等价于 AMP
  `GradScaler` 的 unscale 检查，但提前到每个 micro-batch），归约之后协调者再查一次。
* **更新**：每 `accumulation_steps` 个 micro-step 做一次 Adagrad 更新，按当前
  `loss_scale` 反缩放。
* 所有求和顺序固定（worker 下标顺序 / 样本下标顺序），因此结果与进程调度无关，
  可以逐位比对。

### 溢出时的唯一合法迁移

```python
skipped = replace(
    state,
    grad_acc=(0.0,) * n,                     # 旧 scale 下累计的梯度整体丢弃
    loss_scale=max(loss_scale / 2.0, min),   # 缩放系数减半
    accum_count=0, good_updates=0,
    skipped=skipped + 1,
)
# params 与 accum_sq 保持不变
```

`sim.spec.transition()` 是唯一决定下一状态的函数；单进程基准与多进程协调者
调用同一个它。

## 多进程协议（`sim/coordinator.py`、`sim/worker.py`）

每一步：

1. **起点核对**：每个 rank 的状态指纹必须等于协调者确认过的 `before`。
2. **收梯度**：`prepare` → 各 rank 返回累加梯度与溢出报告。
3. **算候选**：`prepared = prepared_state(before, reduced)`，即“如果应用会是怎样”。
4. **暂存**：`stage(reduced)` → 每个 rank 在本地算出候选参数但**只暂存**，
   回报 `staged_hash`；协调者核对全员一致。
5. **宣布**（先写 journal）：溢出 → 只广播 `abort`；否则广播 `apply`。
6. **终点核对**：每个 rank 指纹必须等于 `post`。

安全要点：

* **整组否决**：任一 rank 报溢出，或归约梯度非有限 → 只发 `abort`，从不发
  `apply`。暂存的候选参数没有写入路径。
* **两阶段**：`stage` 只写 `self.staged`，不碰 `self.state`；`apply` 才写入。
* **epoch 校验**：重放整步时，管道里残留的旧应答按 epoch 丢弃，不会把旧梯度
  当新梯度。
* **恢复**：宣布前的故障 → 整步重放（梯度确定性）；宣布后的故障 → 重启的
  rank 先 `sync` 到权威状态，再重新暂存或直接对齐。

## 故障注入（`sim/protocol.py`）

`FaultPlan` 以 `(worker, step, point)` 为键，全步最多触发一次：

| 协议点 | 位置 |
| --- | --- |
| `after_grads` | 梯度已发出，**决策宣布之前** |
| `after_announce` | 刚读到 `apply`/`abort`，**决策宣布之后** |
| `after_stage` | 已暂存候选参数并答复 `staged` |
| `after_apply` | 已真正应用并答复 `applied_ok` |

故障类型：`crash`（`os._exit(70)`）与 `freeze`（`SIGSTOP`）。
命中时先把 `injected` 回执发给协调者，再执行破坏性动作，因此测试能确证
“故障确实发生在预期位置”。

任务要求的场景对应
`FaultPlan().add(0, 1, AFTER_GRADS, "crash").add(2, 1, AFTER_ANNOUNCE, "crash")`
——即在溢出步的跳步宣布前后各注入一次进程故障。

## 测试

* `tests/test_reference.py`：fp16 饱和、`inf*0→nan`、指纹稳定性、跳步迁移、
  基准确定性、溢出确实出现在最后一个小批次。
* `tests/test_parallel.py`：
  - 多进程与单进程基准逐位一致（3 rank / 5 rank）；
  - 跳步步的原子性：三个 rank 都准备了候选参数、但最终参数**一个字节都没变**，
    且该步从未广播 `apply`；
  - 下一步（`after_skip`）的起点就是基准的 `after` 状态，`grad_acc` 已清零、
    scale 已减半；
  - 宣布前/后、崩溃/冻结、单故障与双故障（前后各一次）共十余种组合；
  - 暂存与宣布之间的直接探测（用原始 `hash` 查询，不做自动修复），确保
    “暂存即写入”这类缺陷会被抓到。

`sim/verify.py` 里的断言只依赖单进程基准，不信任被测实现自己的日志。
