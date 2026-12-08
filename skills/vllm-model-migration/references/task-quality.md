# 任务质量对齐的客户输入

## 原图任务质量与逐题回执

客户在 `environment.execution_mode` 指定 `FULL` 或 `PIECEWISE` 后，EvalScope 保留原生评分、原始 HTTP 字节和每题的 `ModelOutput.id`。记录代理把真实响应编号与适配器当前的 sample ID 关联。回查使用部署时记录的实际引擎调度和各 rank 的图重放。相同题面和重试均按独立 HTTP 尝试记录。原始张量及运行证据存放在执行主机。

`graph_execution.requests` 列出样本、响应 ID、实际结果和轨迹的 SHA256。`verified` 要求所有生成前向都覆盖声明的 rank 和模式，`partial` 表示证据不完整，`fallback` 表示实际观察到 Eager 或其他图模式，`missing` 表示无法绑定同次生成。`scored_response` 标识与原生预测 ID 一致的响应；重试的轨迹单独保留，一题的图覆盖取实际用于评分的响应。历史复核会重读已封存的轨迹。单题轨迹丢失只影响该题的图覆盖结论。普通评测有效性、原生成绩和 GPU/NPU 分差仍按原有评分规则计算。相同工作负载在 GPU 与 NPU 可以使用各平台独立的编译参数。


客户填写普通 NPU 评测清单及已有的 GPU EvalScope 成绩。[完整输入示例](../assets/three-level-alignment.example.json) · [字段定义](customer-task.md#任务质量对齐与-gpu-基线)

## 每份 GPU 基线

每项填写 `dataset` 和非空 `scores`。`subset_list` 可说明 GPU 总分覆盖的子集。NPU 数据由普通评测原始回执提供，按声明的评测器、数据集、子集定位。只有本次有效 EvalScope 结果参与对齐。AISBench 结果保留在普通评测报告中。

## 客户未提供 GPU 基线

有精度意图但没有 GPU 成绩时记录未评估及缺项。普通评测和满足条件的交付继续执行。

## 每条成绩与明细

- 每条成绩填写原生 `metric`。省略 `subset` 表示数据集总分，填写 `subset` 表示学科或子集成绩。指标方向和 NPU 原始单位取自本次 EvalScope 回执。
- 对准确率等有界比例，GPU 的 `0.8`、`80`、`"80%"` 都表示 80%。裸数 `1` 表示 100%，1% 写成 `"1%"`。同一写法也适用于逐题比例成绩。loss 等有自身量纲的指标按原单位填写。
- `max_drop` 的裸数使用 NPU 指标的原生单位。同一分项的 NPU 回执混用比例与百分数时，裸阈值按统一后的比例解释。`"1%"` 表示容许下降 1 个百分点，与原生 `ratio` 下的 `0.01` 等价。退化量恰好等于阈值时达标。
- 提供了总分和逐题明细时，两种依据都参与判定。各自范围的成绩比较两端汇总分；共同样本按子集和稳定题号配对，用原指标聚合后比较。只能逐题比较的指标沿用逐题判定。任一依据失败，该分项进入 Token 定界。
- 一端只有汇总分时，可由另一端的明细还原该端填报范围的成绩。按题均值使用各自的题数，只有分科均值时还需要相应分母。两个范围可以不同。报告分别列出 GPU、NPU 的范围和已知题数，共同题得分单独列出。分科明细合成总分时沿用各科一致的显式阈值，其余情况使用指标的总分默认阈值。

## 客户回执中的任务质量结论

`scores[].comparisons[]` 列出各自范围成绩（`reported_scope`）和共同样本（`common_samples`）的实际判定。逐题配对及退化题号在 `sample_comparison.items` 中。各自范围的已报总分无法提供 GPU 题数时，该题数显示为未知。

`task_quality_conclusion.precision_target` 汇总交集。任一可比项超限为 `fail`，有交集且全部达标为 `pass`，可比项为零为 `not_evaluated`。仅要求性能且没有声明 GPU 成绩时为 `not_requested`。三文件交付另依部署、普通评测和导出回执判断。

## 客户回执中的三层对齐摘要

`alignment_summary` 同时写入终端和客户回执。第一层提供分差、阈值和覆盖缺项。第二层列出选题依据、比较位置数和同前文首差。第三层给出首差位置、NPU/CPU 模块对照、进入 L1 的调用、确认超限的 API 和剩余覆盖缺口。每一层按该层已覆盖的数据、算法和容差给出结论。

## 从未达标分项进入 Token 预测对齐

有已确认失败的分项时自动进入。优先选定有逐题退化依据的题；失败学科无可定位题时可用已核验的该科名册。仅有总分失败且缺少可靠题号时保留“待定界”。缺 GPU 预测包时，从选题清单取得冻结请求，按原 run-id 补包续接。[GPU 采集工具](../skills/vllm-migration-execute/skills/verify-agent/references/gpu-collection.md)

客户可用 `accuracy.token_alignment.raw_logits.atol` 和 `processed_scores.atol` 分别覆盖 0.05、0.001 两项工程初值。比较 GPU 与 NPU 的全词表预测、选中 ID 和结束条件。真实首差位置从 1 计数。客户路径在此步只比较两端预测。

### 按失败位置运行第三遍

同题同前文的首差触发 NPU/CPU 诊断交接。请求冻结题目、模型身份、前文、目标位置、NPU 重放材料和容差。采集方重放首差现场，先对 L0 模块作同输入 CPU 对照，仅对异常调用采集 L1 并用 acc_check 复测。单个 API 缺少对照的原因与已确认超限分开记录。独立的旧双端张量比较入口有自己的[阶段契约](../skills/vllm-precision-align/references/tensor.md)。
