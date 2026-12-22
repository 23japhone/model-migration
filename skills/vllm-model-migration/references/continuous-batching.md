# 连续批处理的三层精度验收

连续批处理允许调度器在每次模型前向前重新组成批次。一个请求结束后，新请求可以占用释放的行。TP 将同一次模型计算切分到多个 rank，每个 rank 都应观察到相同的逻辑请求和 Token 范围。同步调度也可以混批。异步调度允许上一批结果尚未回收时提交下一批。客户端并发、服务端混批、跨前向重叠分别需要不同的证据。

## 配置与判据

单机纯 TP 的测试维度为 Eager、FULL、PIECEWISE，各自配同步和异步，再配 TP1、TP2、TP4、TP8，共 24 个调度与执行组合。将每个需要支持的组合分别用于 BF16 普通 Attention、含 GDN 的 BF16 模型和使用 compressed-tensors 的静态、动态 W8A8 Dense 模型。按实际权重配方选择模型和算子。设备卡数、模型容量或后端版本不满足时，在该格记录阻塞原因。

| 配置 | 第一层任务质量 | 第二层 Token | 第三层张量与实机判据 |
| --- | --- | --- | --- |
| 同步连续批处理 | 原生 EvalScope 并发评分。按原生样本和 response ID 联结 HTTP 尝试、预测和 review | 携带有共享前向的同伴重新发送请求。检查实际成员顺序、输入、位置和选词行 | 重放首差步前的批次，选中非零成员行，核对模块输入输出或实际后端调用 |
| 异步连续批处理 | 另核对引擎与全部 worker 的实际 async 设置。至少一个提交有 previous_pending，才能验收重叠 | 用每次执行的采样状态对象关联延迟返回、输出 rank 候选和调度器接受的 Token | 在队列实际重叠的负载中复现第二层前文和批次。缺少重叠时记录未观察到 |
| FULL、PIECEWISE | 对正式计分响应核对每个 rank 的实际图调用，记录回退 | 核对每步有效行、图描述和 replay。填充行不参与 Token 对比 | 核对同模式实际 replay。FULL 验整图，PIECEWISE 验分段和图外调用。GPU 与 NPU 的图 ID 分别在各自进程内解释 |
| TP2、TP4、TP8 | 每份布局回执的 PID 须匹配该 rank 的就绪 worker。各 rank 应记录同一次前向的相同成员顺序和有效 Token 范围 | 仅输出 rank 的实际全词表行供比较。其余 rank 提供同前向输入证据 | RowParallel 验完整组通信操作数，ColumnParallel 验本地分片与实际 gather。依次移除一个 rank 做负例 |
| 普通 Attention、GDN | 使用原模型服务和同一原生评分器 | 检查含 prefill、decode 以及伴随请求提前结束的样本 | Attention 核对目标查询区间、页表、读长和槽位。GDN 检查卷积和递归的输入状态、行选择、分段边界及写回，实际路由无法绑定的调用保留缺项 |
| 静态、动态 W8A8 Dense | 固定实际量化方式、计算 dtype 和权重清单 | 比较同一前文的原始 logits、处理后分布及接受 Token | 静态检查输入 scale、权重和 dequant scale。动态另核对逐 Token scale 与同一 GEMM，验证非零成员行及跨 rank 操作数 |

第三层的客户入口在 NPU 上重新执行目标步，并使用 CPU 参考比较。Eager 的 L0 观察模块输入输出，L1 对实际超差的调用使用 msProbe 原生 `acc_check`。图内执行核验捕图时布置的观察点及实际 replay。Attention 的 KV 或 GDN 的状态证据需要对应后端的数值快照。独立 GPU/NPU 张量采集按冻结的张量计划运行。HTTP 三步定界按原题请求检查模板、解析与模型原始输出。确认同伴和批次是否复现时查看本次三层对齐的批次回执。[第三层契约](../skills/vllm-precision-align/references/tensor.md) · [运行时采集](../skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md) · [HTTP 三步定界](../skills/vllm-precision-align/skills/three-step-demarcation/SKILL.md)

### NPU 执行

在实际任务的 `environment` 对象填写 `execution_mode` 和 `scheduling_mode`，在 `accuracy` 对象添加 `"continuous_batching": {"max_in_flight": 2}`。保持模型、数据、生成预算和容差在两端一致。选至少三个长度不同的样本以观察成员加入或退出，至少一个生成多个 Token。单题或多个 HTTP 请求从头到尾串行的运行只能提供单请求证据。

将 `MIGRATION_SKILL_ROOT` 指向完整 `vllm-model-migration` 目录。其余环境变量使用本次任务文件、工作目录、context 的绝对路径和唯一运行标识。先查看静态计划，再在分配好的目标机执行已准备好的 context。

```sh
entry="$MIGRATION_SKILL_ROOT/scripts/migrate.py"
python3 -B "$entry" --task "$TASK" --work-root "$WORK" --run-id "$RUN" --plan
python3 -B "$entry" --task "$TASK" --context "$CONTEXT" --work-root "$WORK" --run-id "$RUN"
```

1. 检查实际服务 argv、有效调度器设置和各 rank 回执。使用冷前缀、普通 greedy 采样、单机纯 TP。选择声明的图模式时，另行核实实际执行的图。保留 vLLM、vLLM-Ascend、CANN、驱动、msProbe 与 MindIE Debugger 版本。
2. 第一层保存原生 predictions、reviews、评分报告，以及 `batch-evidence.json` 中每次尝试的实际请求、计分响应和 `batch-trace.json`。检查至少一个目标的 `shared=true`、`errors=[]`，并在 `membership_changes` 找到同一存活请求相邻前向的 `joined` 或 `departed`。成员仅换行号不会计作进出批。异步重叠查看 `overlap` 和相应提交的 `previous_pending`。时间相交的 HTTP 请求单独不能证明服务端混批。
3. 第二层使用首轮逐题差异触发选题。核对 `batch-replay.json` 的 `status`、`shared`、`overlap` 和目标 trace。按 `forward_id` 核对各 rank 的 `token_range`、`input_ids`、`positions`、物理采样行和输出序号。检查至少一题的目标行大于零。记录 GPU 参考的 `mixed`、`single_request` 或 `unknown`。逐 Token 数值结果与调度现场是否复现分别报告。
4. 第三层用第二层实际首差触发 L0。由实际失败的模块进入 L1。记录模块、rank、调用序号、输入摘要、CPU 复算结果和未覆盖 API。对图模式检查原图与重捕图的实际执行轨迹。Eager 普通模块可保留整次物理前向，按 `batch_scope` 区分整批比较与成员切片。重放不一致保留 `not_reproduced`。若此次模型和样本没有触发第二或第三层，记录“未触发”，另用已有、可重复的差异用例验收下游链路。
5. 在独立验收副本上做负例，交换两个内容相同题目的响应身份、删去一个 rank 的布局、改变同伴在首差前的一个 Token。依次应看到评分身份失败、批次证据不完整、诊断现场未复现。每格保留运行标识、原始回执路径、结果和原因。

### GPU 参考

`gpu_collect.py` 的默认路径逐题独立重放。需要实测混批参考时，在 `--engine-config` 的 JSON 中增加 `"continuous_batching": {"max_in_flight": 2, "scheduling_mode": "async"}`，也可选 `sync`。目标和同伴合计至少两个请求。若只选中一道差异题，可在该配置对象的 `companions` 数组中提供冻结的 `prompt_token_ids` 和可选 `generation_config`。这些同伴参与实际调度，逐题预测包只交付目标样本。按所选执行模式配置 `compilation_config`。在 GPU 主机上将 `MIGRATION_SKILL_ROOT` 指向同一版本的完整 Skill，再执行：

```sh
verify="$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts"
python3 -B "$verify/gpu_collect.py" --request "$REQUEST" --model "$MODEL" --devices "$DEVICES" --engine-config "$ENGINE" --output "$GPU_OUT"
```

另需实际 GPU 原生并发评分时，在 `gpu_http_quality.py prepare --sample` 的样本清单内填写同一 `continuous_batching` 对象。每个 case 包含 subset、sample_id、实际 prompt_token_ids 与 generation_config。可用 native_index 显式指定原生题号，缺省采用该子集内的清单顺序。

```sh
python3 -B "$verify/gpu_http_quality.py" prepare --sample "$SAMPLE" --devices "$DEVICES" --mode "$MODE" --output "$SESSION"
python3 -B "$verify/gpu_http_quality.py" seal --sample "$SAMPLE" --capture "$SESSION" --evalscope "$NATIVE_OUT" --dataset "$DATASET" --subset "$SUBSET" --index "$INDEX" --metric "$METRIC"
```

在 prepare 与 seal 之间，用 prepare 输出的环境与实际参数启动对应的 GPU 服务，运行一次原生 EvalScope 多题评分，设置相同并发度。每个索引单独 seal，按响应 ID 对应同一题的 HTTP、scheduler 和各 rank 前向，原生总分与子集分保存在报告原件，逐题值来自 review。离线 GPU Token 采集输出的 review 会注明未运行评分器。
