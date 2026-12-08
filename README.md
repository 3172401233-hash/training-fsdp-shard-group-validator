# training-fsdp-shard-group-validator

验证 FSDP shard group、unshard、成员重排和故障恢复的一致性。

## 问题背景

训练成员掉线并重新加入后，FSDP shard 会按新的成员顺序重新分配。若代码仍只使用稳定的
`group_id` 调用 `unshard`，或缓存旧 group 的分片布局，集合通信就可能把新分片按旧顺序
拼接。输出张量的元素总数和形状仍然正确，但内容已经来自错误的 shard 映射，形成静默参数污染。

本仓库是纯 Python 标准库实现的**确定性校验器/故障演练模拟器**：不导入 PyTorch、
`torch.distributed` 或 NCCL，也不访问 GPU/网络；它把真实 FSDP 需要保证的版本与成员
不变量抽成可执行模型，并用反复故障注入验证正确性和三项恢复 SLO。

## 核心不变量

每次 `unshard` 都必须绑定同一个 group generation 下的完整身份：

- `group_id`：稳定的 FSDP shard group 名称，允许被重排后的新 generation 复用；
- `generation` / `layout_version`：成员变化或 shard 重分配后单调递增；
- `members` 与 `membership_digest`：集合通信成员及顺序必须完全一致；
- `communicator_id`：每次重配使用新一代通信器；
- `param_version`：unshard 出的参数必须对应唯一已提交参数版本；
- 每个 shard 的范围、长度和 checksum 必须与 ticket 一致。

旧 generation 的 ticket 必须被 fence 并拒绝进入集合通信；恢复完成后，所有 rank 必须
原子切换到新 `GroupRef`，再执行带校验的 all-gather。旧 generation 的张量缓冲应释放或
复用，只保留最小 tombstone 用于识别陈旧句柄。

内置复现场景使用 8 个 rank、64 个逻辑元素。`rank-3` 重连后新顺序为
`[rank-0, rank-1, rank-2, rank-4, rank-5, rank-6, rank-7, rank-3]`。旧布局仍按
`[rank-0 ... rank-7]` 拼接当前新分片时，输出长度仍是 64，但位置 `24..63` 的 40 个
元素全部错误；安全路径按新 generation 拼接后与权威参数逐元素一致。

## 文件

- `fsdp_shard_validator.py`：分片规划、版本化 group registry、陈旧 unshard 复现、
  ticket 校验、时间线审计器、故障演练、SLO 指标和命令行入口。
- `test_fsdp_shard_validator.py`：29 个 `unittest` 用例，覆盖精确错误位置、版本栅栏、
  成员不一致、校验和损坏、JSON 场景、CLI、多种子拓扑和 SLO 失败分支。

## 运行测试

```bash
python -m unittest
```

已在当前环境用 Python 3.14.4 与任务指定的 CPython 3.8.2 分别运行，结果均为
`Ran 29 tests ... OK`。代码只使用标准库，并避免 Python 3.9+ 专属语法。

## 命令行

运行默认 16 轮反复 kill/重排演练并输出中文报告：

```bash
python fsdp_shard_validator.py
```

调整轮数和随机种子，输出机器可读 JSON：

```bash
python fsdp_shard_validator.py --cycles 32 --seed 20261209 --json
```

`--strict` 会在正确性、恢复时间、吞吐或显存 SLO 不满足时返回非零退出码：

```bash
python fsdp_shard_validator.py --cycles 16 --json --strict
```

查看内置“旧 group ID 误入 unshard”时间线审计；该场景故意包含缺陷，因此
`--strict` 下退出码为 1：

```bash
python fsdp_shard_validator.py --demo-scenario
python fsdp_shard_validator.py --demo-scenario --json
python fsdp_shard_validator.py --demo-scenario --strict
```

审计自定义 JSON 时间线：

```bash
python fsdp_shard_validator.py --audit examples/scenario.json --json --strict
cat scenario.json | python fsdp_shard_validator.py --audit -
```

## SLO 与演练模型

| 验收项 | 模型/断言 | 默认结果口径 |
| --- | --- | --- |
| 结果正确 | 每轮安全 unshard 与权威参数逐元素相等且 checksum 相同；旧路径必须复现内容错误 | 100/100 轮安全正确，100/100 轮复现旧路径错误，拦截 100 次陈旧调用 |
| 恢复时间 ≤ 30 秒 | 累加故障检测、fence、注销、重连延迟、generation 提交、reshard、barrier、校验和句柄重绑 | 默认 100 轮最大约 `2.10s`，远低于 30s |
| 恢复后吞吐 ≥ 故障前 75% | 基线每 step `0.10s`；恢复后前 3 step 有可审计 warmup 衰减，统计 10 个 step | 最小吞吐比约 `0.965` |
| 显存峰值 ≤ 无故障基线 | 按每 rank 的参数分片、梯度分片、Adam 两个状态、完整 unshard 缓冲和通信 staging 记账；重配时复用同一参数槽和 unshard 缓冲 | `recovery_peak / baseline_peak = 1.000` |
| 反复故障 | 固定种子随机选择终止成员，每轮把 group 顺序非恒等旋转并递增 generation/layout | 支持多种子、`world_size >= 2`、`numel >= world_size` |

这些时间、吞吐和显存数字是确定性容量模型，用于在无 GPU/无真实训练框架的环境中验证
协议和恢复策略；它们不是在真实 NCCL 集群上测得的物理性能。接入真实 FSDP 时，应把
`safe_unshard` 的 ticket 校验放到实际 `unshard`/all-gather 之前，并将模型中的阶段耗时与
显存记账替换为真实时钟和 `torch.cuda.max_memory_allocated()`。

## 库用法

```python
from fsdp_shard_validator import DrillConfig, run_fault_drill, FSDPShardValidator
from fsdp_shard_validator import build_stale_group_scenario

report = run_fault_drill(DrillConfig(cycles=16, seed=20261209))
assert report["passed"]
assert report["summary"]["max_recovery_seconds"] <= 30.0
assert report["summary"]["min_throughput_ratio"] >= 0.75
assert report["summary"]["max_memory_ratio"] <= 1.0

audit = FSDPShardValidator().analyze(build_stale_group_scenario())
assert not audit.ok
assert "shape_correct_wrong_content" in [v.code for v in audit.violations]
```

也可以直接构造版本化 group：

```python
from fsdp_shard_validator import ParameterSnapshot, make_group_ref, build_shards
from fsdp_shard_validator import VersionedGroupRegistry, safe_unshard

parameter = ParameterSnapshot.deterministic(numel=64, version=1)
ref = make_group_ref("fsdp-shard-group-0", 0, [f"rank-{i}" for i in range(8)], 1, 0, 64)
registry = VersionedGroupRegistry(ref.group_id)
registry.register(ref, build_shards(parameter, ref))
result = safe_unshard(registry, ref, parameter)
assert result.values == parameter.values
```

## 时间线 JSON 格式

顶层字段：`name`、`numel`、`param_version`、可选 `values`、`events`。事件按数组顺序回放。

常用事件：

- `parameter_init`：`version`、可选 `values`；
- `group_init` / `group_reconfigure`：`group_id`、`generation`、`members`、
  `param_version`、`layout_version`、`numel`、`communicator_id`；
- `member_fail` / `member_rejoin`：`group_id`、`member`（或 `rank`/`worker`）；
- `unshard`：`group_id`、可选 `generation`、`param_version`、`layout_version`、
  `members`、`communicator_id`、`shape`、`assembled_checksum`、`expected_checksum`、
  可选 `assembled_values` 和 `participant_reports`。

缺少 `generation`、使用旧 generation、参数/布局版本不一致、成员顺序不一致、通信器不一致或
checksum 不匹配都会产生违规和对应恢复动作；形状正确但 checksum 错误会明确标记为
`shape_correct_wrong_content`。

## 生产修复要点

1. 不要把稳定 `group_id` 当作集合通信身份；句柄必须携带单调 `generation` 和成员摘要。
2. 成员终止时先 fence 旧 generation，阻止旧 ticket 进入 all-gather。
3. 成员重连后从一致参数版本重建 shard 布局和新一代通信器，而不是复用旧布局缓存。
4. 所有 rank 在 barrier 后发布同一份 `(param_version, layout_version, members, comm_id)`。
5. unshard 后同时校验形状、范围、checksum 和权威参数内容；失败结果禁止进入训练。
6. 恢复过程复用分片槽和 full-parameter 缓冲，避免新旧 generation 张量同时驻留导致显存峰值上升。
7. 将故障注入、30 秒恢复、75% 吞吐和显存峰值阈值纳入 CI 或混沌演练，重复执行并保留报告。
