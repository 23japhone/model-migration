# 后续工作与验收出口

本路线图记录当前已知缺口及建议顺序，不承诺日期、不授权自动实施。需求范围仍以 [功能规划汇总](MODEL_MIGRATION_FEATURE_PLAN_SUMMARY.md) 为准；路径契约唯一维护于 [架构第 9 节](ARCHITECTURE.md#9-路径与资源契约)，当前检查事实见 [验证](TESTING.md#当前验证基准)。

客户默认值与 prompt 补值、三文件交付、EvalScope 共用安装/续接/交接核验、路径兼容、功能输入预算及空闲优先共享 NPU 部署均已合入本地 `dev`，版本见 [项目当前状态](PROJECT_BRIEF.md#当前状态)。严格客户字段、环境选择与冻结、请求生成、子集选择、共享预算、恢复与整体发布已有离线回归；下表仅列仍待验收或建设的范围。

| 顺序/工作 | 前置与范围 | 验收出口 |
| --- | --- | --- |
| 1. 专项离线验收 | 在现有客户及旧接口回归基础上，补齐完整编排协议、取消与超时的专项验收 | 对应场景实际执行并保留终态、部分成果与资源归属证据；已有定向测试不能代替完整专项 |
| 2. 宿主发现与调用 | 选定宿主和安装方式；保留完整技能资源 | 宿主可发现、选择并调用所需入口，无重复/遗漏；不推断所有宿主递归兼容 |
| 3. 扩展客户流程实机覆盖 | Atlas A3 的 Qwen3-4B、独占 TP1、GSM8K 单题已完成单次客户入口及三文件交付。后续按需选择其他模型、数据集、SDK 与设备组合。[A3 验收](TESTING.md#atlas-a3-单次客户入口验收) | 取得所选组合的必需精度及独立导出回执。安装或配置漂移、上下文不足及失败续接继续按实际场景取证，保留部分成果及资源状态。 |
| 4. 共享 NPU 实机验收 | 当次获准的可见设备池、合法 TP、真实模型/KV/运行开销配方；包含全部四卡被占用但逐卡预算满足的场景 | 真实驱动/容器共享启动、功能、精度和交付通过；验证固定比例、5%预留、启动前资源变化阻塞、自有 worker 完整归属及外部进程正常变化，保留失败和用户决策证据 |
| 5. 下游性能优化入口集成 | 独立消费者已按 A3 交接回执启动同一镜像、读计划并写回。性能优化 Manager 的基准调用仍接收宿主机可执行的 benchmark_python。[启动前核验契约](../skills/vllm-model-migration/references/evalscope-installation.md#性能启动前只读核验) | 在下游明确支持容器命令前缀后，用获准负载验证实际 benchmark 进程、计划和原生结果。当前验收覆盖安装、精度和独立性能交接，正式压测及 Manager 端到端消费待验收。 |
| 6. 持续验证工具 | 明确维护范围和依赖策略后另立任务 | 补测试、复杂度/依赖边界工具或 CI，运行后才登记为可用门禁 |

离线验证不能替代实机验证；宿主验收和目标环境验收可在各自前置满足后独立安排。某项受阻不抹去其他项的有效证据，但不得宣称整仓交付通过。

镜像 editable 探测、原生数据集接口、token 长度、已退出同名容器自动替换及功能模板/预算修复均已有代码和相应验证。自动替换与新建服务功能也已在原服务器执行，具体范围见[验证记录](TESTING.md#当前验证基准)。其他模型与下游 Manager 的验收范围见上表。设备先搜索全空闲组合，必要时按占用卡数、TP和卡号选择满足逐卡预算的共享组合；该策略不代表已完成 TP 性能对比，详见[共享部署契约](../skills/vllm-model-migration/references/customer-observations.md#空闲优先与共享部署)。此前直接部署与单组性能基线的证据、失败候选和续接约束见[续跑记录](TESTING.md#2026-11-03-qwen35-27b-断点续跑与直接部署)，它们不把性能优化变为本Skill的自动执行职责。

当前交付包括客户模板与流程、旧接口兼容、三文件生成/导出及离线测试，以及规则文档、结构基线和随仓库提供的 [开发技能和审计工具](DEVELOPMENT_SKILLS.md)。未来任务遵循 dev 分支开发、commit 与本地合入分别授权、main 由用户手动同步的规则。AISBench 三文件交付不在当前验收承诺内，扩展需要另行明确需求。

## 客户三层精度实机验收

连续批处理已完成离线验证。单机纯 TP 的 24 个配置（Eager、FULL、PIECEWISE × 同步、异步 × TP1、TP2、TP4、TP8）仍待按模型和配方在 GPU、NPU 验收。每格保留实际计分响应、共享前向和成员变更，异步另验在途重叠。下游未触发时记录该状态。[三层实机验收矩阵](../skills/vllm-model-migration/references/continuous-batching.md)

已验收的四组图模式配置均完成三文件交付，GPU/NPU 在 GSM8K 同题上均为 0 分。逐题翻转自动触发的三层流程仍待实机验收。在汇总分达标但有逐题翻转的任务上，核对首轮 `sample_agreement` 和 `next_action.diagnostic_scopes` 中的翻转方向、题号与 Token 选题。取得双端预测后，在同题同前文比较首差。若确认首差，在 NPU 重放该位置并核对 L0 的模块输入、权重、逐输出槽位的 CPU 比较结果和覆盖缺口。遇到超限模块调用时，再核对 L1 中已证实的 API 超限与缺少 CPU 对照的调用。独立 GPU/NPU 张量包的 TP=2 比较仍需按计划核对两个 rank 的原件。[图模式实机覆盖与缺口](TESTING.md#整图和分段图的精度流程) · [逐题契约](../skills/vllm-model-migration/references/task-quality.md)

2026-12-04，版本 `98b1bcc` 在 Qwen3-14B 单卡 BF16 同步 Eager 的固定输入上完成了预填充和解码的 L0 采集与 CPU 重算。历史超差调用仍待定位。容器内 CPU 复算的真机验收需用同一诊断请求执行两次，核对两轮各自的采集回执、前向及实际容器身份。由真实质量退化题触发的首差交接仍待验收。[历史覆盖与超差数](TESTING.md#qwen3-14b-的-l0-模块重算) · [容器路径验收步骤](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#在目标机器验收-l0)

固定 prompt 的 `attention-replay` 已在实机完成 prefill 与跨页 decode 的逐层比较。历史和当步 K/V 已逐字节对齐，专项待定位的是内外 attention 输出超出 BF16 容差的原因。[实机结果与复核依据](TESTING.md#qwen3-14b-的定点-attention-重放)

已声明量化模型的部署验收流程已有[离线回归记录](TESTING.md#已声明量化模型的部署验收)。目标机仍需按实际模型、镜像、TP 和执行模式分别验收，保留各 rank 的量化调用与请求回执。[目标机验收步骤](../skills/vllm-model-migration/skills/vllm-migration-execute/references/quantized-deployment.md)

W8A8 Dense 的 TP2 图诊断在目标机上按静态、动态和 `FULL`、`PIECEWISE` 的四种组合验收，每组覆盖 prefill 和 decode。验收需核实两个 rank 的实际图重放、L0 的量化、GEMM 和通信对照，以及 L1 对本地超差和通信超差的复测。原生 msProbe `acc_check` 单独记录。[TP2 图模式验收步骤](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#w8a8-tp2-图模式验收)

本路线图的范围排除 SGLang 迁移、性能优化执行、重新量化、训练、多机调度和宿主插件发布。
