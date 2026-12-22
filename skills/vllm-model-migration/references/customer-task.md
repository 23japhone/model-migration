# 客户输入与三文件完成合同

客户用 prompt 说明部署和评测意图，用 `migrate.py --task task.json` 提交参数。可复制[普通任务模板](../assets/template.json)、[含 GPU 基线的质量评测示例](../assets/task-quality.example.json)或[三层精度对齐完整示例](../assets/three-level-alignment.example.json)，按本次任务替换示例值。Agent 准备的 context 另见[执行与续接](customer-observations.md)。客户入口与旧 `--request` 互斥。

## 字段

最小合法结构是 `{"model": {}, "environment": {}, "accuracy": {}}`。三个对象均必填。`model` 标识模型和权重，`environment` 限定部署环境，`accuracy` 选择普通评测和精度对齐条件。各组内可按下表省略字段。静态计划可接受三个空对象，实际部署仍须能确定模型、镜像和可用设备。入口拒绝未知字段、重复 JSON 键，以及旧字段 `served_model_name`、`vllm_ascend_image`、`evaluator_python`、`deployment`。

对支持“未指定”的字段，省略、`null` 和 JSON 整数 `-1` 等价。`-1.0`、字符串 `"-1"`、布尔值和空白字符串均不能作为缺省标记。嵌套对象中的必填项仍需给实际值，例如 `gpu_score: 0` 表示真实零分。设备、普通评测数据集和子集列表显式填写时须非空。路径指执行主机上的绝对路径，可含空格，禁止包含 `..`。性能 Skill 输入记录器的缺省写法另按其自身契约。

入口先校验原始 JSON 和显式值，再用 prompt 中的明确要求补齐未指定字段。下表的缺省行为适用于这两处都未指定的情况。双方显式值冲突时集中确认。Agent 的 `prompt_fields` 使用两层字段路径，数据集条目按名称和顺序合成。环境前置检查、路径保护和业务执行共用一次合成结果。流程保留原始输入并冻结实际选择。调整首差诊断的张量容差时，见[输出与恢复](#输出与恢复)。

### 模型、环境与普通精度测试

| 字段 | 含义及格式 | 是否必填 | 缺省行为 |
| --- | --- | --- | --- |
| `model.model_repository_id` | 模型来源，格式为 `namespace/repository` | 找不到完整本地权重时必填 | 复用核验完整的本地模型。若同时给出 ID 和本地路径，还会核验模型身份。 |
| `model.path` | 本地模型权重目录 | 否 | 查 ModelScope 和 Hugging Face 的实际缓存。多个可用快照时须指定路径。需下载时写入所选来源缓存根下的 `customer-models/<仓库ID>`。 |
| `model.model_name` | 任务记录、结果展示和 API 调用共用的 vLLM 服务名 | 无法从模型解析时必填 | 依次取已核验的来源仓库 ID、配置中的仓库 ID、模型类型或唯一架构名。 |
| `environment.image_name` | 部署镜像的 tag、digest 或镜像 ID | 否 | 从官方 Quay 选最高基础版本，冻结标签和目标平台 digest。变体须显式指定。见[缺省镜像选择](#缺省镜像选择)。 |
| `environment.execution_mode` | `eager`、`FULL`（整图）、`PIECEWISE`（分段图） | 否 | 缺省沿用 Eager。图模式默认同步调度、单活动请求。开启连续批处理后，按所选调度模式和部署容量运行。两种路径都要求冷前缀和单机单卡或纯 TP。非量化模型使用 BF16，已声明量化的模型按配方指定计算 dtype。正式请求按各 rank 实际重放核实。[量化部署验收](../skills/vllm-migration-execute/references/quantized-deployment.md) |
| `environment.graph_diagnostic_bytes` | 正整数字节数 | 否 | 指定 FULL 或 PIECEWISE 时，每个 worker 用于捕图诊断观察值的设备内存预算；客户入口默认每卡 2 GiB。预算分配到实际捕图桶，耗尽时回执列出缺少的观察值。 |
| `environment.scheduling_mode` | `sync` 或 `async`，控制引擎提交与结果回收 | 否 | 启用连续批处理时默认为 `sync`。实际模式由引擎和各 rank 回执核验。 |
| `accuracy.continuous_batching` | 对象，可填整数 `max_in_flight ≥ 2` | 否 | 省略时沿用原工作流。`{}` 启用受控并发，默认同时最多 2 个评测请求。部署配方的 `max_num_seqs` 须覆盖此值。[运行配置及实机验收](continuous-batching.md) |
| `accuracy.max_output_tokens` | 1 至 8192 的整数 | 否 | 功能用例和 EvalScope 共用的生成上限，缺省为 8192。按真实最长输入加上此值规划上下文。两端质量成绩和 Token 复测使用同一生成预算。 |
| `environment.container_name` | Docker 容器名，最长 101 个字符 | 否 | 优先用 `vllm_<最终模型名>`，必要时规范化并附加稳定哈希。 |
| `environment.available_npu_devices` | 本任务允许使用的物理 NPU ID，须为非负整数且无重复 | 否 | 将主机实际发现的全部 NPU 纳入候选池，再按容量和可用性选卡。 |
| `accuracy.datasets[].evaluator` | 本条普通精度评测的工具，可填 `evalscope` 或 `aisbench`，大小写不敏感 | 每个显式条目必填 | 省略整个数据集清单时生成两个 EvalScope 条目。含 AISBench 的任务保留各项结果，整单三文件导出暂不支持。 |
| `accuracy.datasets` | 普通精度测试的数据集数组，每个评测器与数据集名称的组合唯一，按声明顺序执行 | 否 | 依次生成 `ceval` 和 `gsm8k`。显式选择时只使用列出的数据集。 |
| `accuracy.datasets[].name` | 原生评测工具中的数据集标识 | 每个显式条目必填 | 无默认名称。 |
| `accuracy.datasets[].path` | 执行主机上的数据集目录 | 除 `ceval`、`gsm8k` 外必填 | `ceval` 使用 `/data/ceval`，`gsm8k` 使用 `/data/gsm8k`。 |
| `accuracy.datasets[].subset_list` | 普通测试要测的子集名数组，名称唯一 | 否 | 取该版本原生 adapter 声明的全部实际子集。 |
| `accuracy.datasets[].limit` | 每个所选子集取前 N 题，N 为正整数 | 否 | 每个子集取全量，归一化后为 `null`。该上限仅用于普通精度测试。 |

默认模型名依次取当前资产绑定的来源/身份复核仓库 ID、实际 config.json 中符合 namespace/repository 格式的 _name_or_path、非空 model_type、唯一 architectures 项。配置文件须与模型回执中的文件摘要及 metadata 一致。只有本地路径的 _name_or_path 不采用；来源 ID 冲突先处理冲突，不以架构兜底掩盖。架构名称和配置名称只作为服务别名，不反向写入 model_repository_id，也不证明仓库身份；所有候选不可用时要求明确 model_name。

默认容器名先尝试 vllm_ 加模型名，合法时保持原样；否则将连续非法字符替换为 -，去掉两端替换分隔符，空结果用 model，截取最多 83 字符，再加连字符及原模型名 SHA256 前 12 位。显式容器名只校验、不改写。模型服务/API 名称原样保留，不套容器名规则。

默认数据目录已有完整数据先校验复用，缺失时按现有官方来源准备；权限不足或已有内容冲突时阻塞，不静默换目录。显式只选择一个数据集时不追加另一项；显式列表中的 name 不允许缺失/null/-1，不按列表位置猜测。

新建图服务在捕图前安装诊断观察点。因此部署功能用例、正式评测和定点重放能使用这些实际图实例，快照会占用额外设备内存。对于已在运行的其他服务，只能使用其原先封存的张量；另启诊断服务时，需要逐项复核部署工件、编译分段以及目标步数值。[原图诊断契约](../skills/vllm-precision-align/references/tensor.md#full-与-piecewise-的目标步诊断)

### GSM8K 子集与题数

客户 EvalScope 流程使用数据准备生成的原生目录：GSM8K 的 README 声明唯一 main 配置并设为默认，明确映射 train.jsonl/test.jsonl。subset_list=["default"] 通过原生加载器选择默认配置，["main"] 明确选择 main；整数 -1、null 或缺省不覆盖 adapter 的子集声明，当前 GSM8K 展开为 main。三种选择加载同一份测试文件，保留各自显式选择及回执名称，不在输入中互换名称；default/main 不应作为两个不同题集重复评测。

subset_list 的 -1 不控制题数。limit 为正整数 N 时取 test.jsonl 的前 min(N, 实际行数) 条，缺失/null/整数 -1 时为完整测试文件；train 和 socratic 文件不计入测试题数。题数以本次准备和原生预检实际记录为准，不写死为官方样本数。旧目录需重新准备并绑定新回执，不能用新规则改写历史证据。

### 任务质量对齐与 GPU 基线

第一层读取本次普通 EvalScope 评测的有效回执，再与 `accuracy.gpu_baselines` 中的 GPU EvalScope 成绩比较。GPU 与 NPU 各自提供多少数据就比较多少交集。缺少基线时记录缺项。本阶段新增 NPU 评分请求为零。[成绩交集与客户结论](task-quality.md)

| 字段 | 填写方式 |
| --- | --- |
| `gpu_baselines[].dataset` | GPU 实测数据集名称，必填。 |
| `gpu_baselines[].subset_list` | 可选的 GPU 总分覆盖范围，省略表示未声明。 |
| `gpu_baselines[].scores[]` | 至少一条成绩，同一基线内的指标、子集组合唯一。 |
| `scores[].metric` | 必填，使用原生指标名。有界比例分数可填 0.8、80 或 "80%"，三者等价。 |
| `scores[].subset`、`gpu_score` | 总分只填分数；学科分还需填子集。真实零分填 0。 |
| `scores[].sample_results` | 每题填 `sample_id`、`score`，跨子集重号时填 `subset`。有汇总分时共同题也参与判定。只有明细时可按原规则还原该端填报范围的成绩。 |
| `scores[].max_drop` | 可选，裸数沿用原生单位。比例指标可填 "1%" 表示 1 个百分点，边界相等算达标。非负比例型指标的默认值为 GPU 分数的 1%，任意零点分数使用零阈值。 |
| `scores[].sample_policy` | 可选，需要逐题基线。二元指标填写 `max_regression_rate`，连续指标填写 `max_sample_drop`。 |
| `gpu_baselines[].sample_identity` | 仅当逐题基线使用原生数字索引时填写。按子集绑定数据与选样摘要，见[逐题身份与判定契约](task-quality.md#每条成绩与明细)。 |

### Token 预测对齐与张量对齐

第一层已确认的逐题翻转、逐题超容差或汇总失败触发 Token 定界。未填写 `accuracy.token_alignment` 时使用工程初值 `raw_logits.atol=0.05` 和 `processed_scores.atol=0.001`。两项均可单独覆盖，显式零生效。选题与两端预测包在同一质量报告下绑定。没有可靠题号的范围记为待定界。

在同题、同前文确认首个异常后，工作流生成 NPU/CPU 诊断请求。可用 `accuracy.tensor_alignment.atol`、`rtol` 覆盖 L0 的浮点容差。省略的项按采集张量的实际 dtype 取默认值。阶段自动执行同输入 CPU 模块对照，只有超限调用才进入 L1。客户回执记录各模块、API 判定及覆盖缺口。

### 三层精度对齐完整示例

[完整 JSON 示例](../assets/three-level-alignment.example.json)指定 C-Eval 的两个子集各最多 100 题，另测 GSM8K。C-Eval GPU 总分 0.80 允许下降 0.01。NPU 总分达到 0.79 即可通过这一项；会计分项和 GSM8K 总分各自判断。未声明 GPU 总分范围时在报告中注明。

将 `MIGRATION_SKILL_ROOT` 设为完整 Skill 的安装目录，在存有 `task.json` 的包外目录执行以下静态检查。合法输入返回 `status=not_run`。

```bash
python3 -B "$MIGRATION_SKILL_ROOT/scripts/migrate.py" --task task.json --work-root ./runs --run-id alignment-example --plan
```

### prompt 补齐数据集字段

仍使用 `prompt_fields["accuracy.datasets"]` 列表，不接受 `accuracy.datasets.0.limit` 等索引路径。JSON 与 prompt 都提供列表时，name 序列必须完全一致，包括数量和顺序；增加、删除、改名或重排集中报告选择冲突。prompt 给出完整新清单时每项包含 name、evaluator。补充 JSON 已选条目时，名称唯一可只写 name；同名多工具须明确 evaluator。

在对应条目内逐字段处理 path、subset_list、limit：一边缺失/null/整数 -1、另一边明确时采用明确值；双方明确且相同则接受，不同则报告含数据集名称和字段的冲突。prompt 未指定项不清空 JSON 的明确要求。subset_list 是一个完整字段，不拼接、求并集或重排；空列表及非法显式值仍拒绝。校验部分 prompt 条目时可以省略 JSON 已有的自定义数据集路径，但原始 JSON 本身缺少必需路径仍无效，不能靠 prompt 修补。

例如 JSON 已按顺序选择 ceval、gsm8k，ceval 的 limit 和 subset_list 未指定，Agent 可生成：

```json
{
  "prompt_fields": {
    "accuracy.datasets": [
      {"name": "ceval", "limit": 20, "subset_list": ["computer_network"]},
      {"name": "gsm8k"}
    ]
  }
}
```

结果保留原路径、顺序和 gsm8k 要求，只补齐 ceval 的两项；JSON 若已明确 limit=100，则与 20 冲突，不覆盖。JSON 整组 datasets 未指定时，prompt 列表就是完整选择，不追加默认项；两边都未指定才生成默认 ceval/gsm8k。

合成后才应用静态默认和路径检查。原始 task/inputs 不变，声明、数据准备、原生 catalog、精度请求和交付使用同一实际选择。续接仅允许不同写法得到相同的冻结声明；改变已冻结路径、limit 或子集须新任务，不复用旧 catalog/精度结果。冲突诊断中的索引只用于定位，不代表新增 prompt 路径接口。

### 计划、模型与镜像身份

--plan 仅做 JSON 结构校验与静态补值，status=not_run；uncovered 列出待解析的模型名、容器名和设备池，并明确尚未合成 prompt。计划不读取 context，预览中的后端和默认参数不是最终执行选择。不读取 config、不探测 NPU、不安装或下载，也不创建运行目录。实际解析失败仅阻塞依赖消费者；独立准备继续。

`model_repository_id` 表示模型来源与身份，`path` 表示本地位置，二者不能混淆。两者同时提供时，先核验本地权重完整性，再核对本地模型与指定仓库的身份一致性；自动发现的本地缓存同样须核对。已有完整权重在身份一致后优先复用，不因进入流程就重新下载，也不未经允许覆盖。身份冲突时向用户集中确认实际模型；身份不明时由 Agent 继续查来源证据，只有无法可靠确定的必要信息才询问用户。不能以本地完整为理由忽略仓库 ID，也不能仅凭 model_name 或目录名认定模型存在或身份一致。

模型发现只负责完整性与来源候选。完整本地模型且显式给出仓库 ID 时返回 `local_identity_review_required`；Agent 按[身份复核契约](customer-observations.md#模型身份复核)提交绑定仓库 ID、实际路径、文件清单摘要和实际来源证据的复核。只有 `match` 才能进入模型准备、迁移及后续精度；`conflict` 保留资产并请求用户决策，`unknown` 或缺证据保持阻塞，独立数据准备继续。仓库 ID=-1 时允许核验并复用本地模型，但不声称已核对上游仓库身份。

缺权重且仓库 ID=-1 时要求补充；明确仓库 ID 先查 ModelScope，确认不存在才查 Hugging Face。网络、鉴权和未知 SDK 错误保持原类别，不能当作不存在；只有两边均确认不存在才提示更正 ID。已有部分文件不覆盖其冲突内容，远程准备核对后补齐缺失文件。

客户名称进入 vLLM 的 `--served-model-name`、功能验证及精度请求的 API `model`，并保存在客户记录中；下游 vLLM 配置的 `served_model_name` 等原生字段不改名。旧 task 和旧结构回执拒绝续接；请按新模板建立新任务。原输入和历史回执不回写，不继承“本地权重覆盖仓库 ID”的旧结论。

### 缺省镜像选择

当 `environment.image_name` 缺失、为 `null` 或整数 `-1`，且 prompt 也未指定镜像时，正式流程从[官方 Quay 镜像仓库](https://quay.io/repository/ascend/vllm-ascend?tab=tags)分页读取有效标签。仅比较 `vX.Y.Z`、`vX.Y.Z.postN`、`vX.Y.ZrcN` 三种基础镜像。先按数字选最高的 `X.Y.Z`，再在这一版本内依次优先最高编号的修订版、正式版、最高编号的候选版。例如，同时存在 `v0.30.0`、`v0.31.0rc2` 和 `v0.31.0rc10` 时选 `v0.31.0rc10`；新任务在 `v0.31.0` 发布后选正式版，随后有 `v0.31.0.post1` 时选修订版。

需要 A3、310P、openEuler 等变体时显式填写完整镜像引用。模板中的具体 tag 也是显式选择；希望使用上述默认值时可删除该字段。Agent 根据选中镜像、目标硬件和官方资料核验配方及兼容性。

同一任务续接沿用已选标签，已取得目标平台 digest 后也固定该 digest。目标 Docker 中匹配的镜像可直接复用，确认缺失才按 digest 拉取。标签列表不完整、平台无法唯一匹配或已有同名镜像身份冲突时，该步报告阻塞或失败，保留现场，不自动降级。

### 调试工具准备

新建自有 NPU 服务时，部署步骤使用最终服务 Python 自动补装缺失的 msProbe 和 MindIE Debugger。默认在线；现场离线时在 Agent context 提供 `debug_tool_install.wheelhouse`。可在部署报告的 `detailed_report.debug_tools` 查看每个包的结果及回执。[离线目录和现场验收步骤](../skills/vllm-migration-execute/skills/verify-agent/references/contract.md#调试依赖自动准备)

### EvalScope 环境准备

客户 JSON 不增加安装配置。新任务首次正式准备或显式升级时，由公开准备操作调用随包原版 install_evalscope.py，默认在独立 CPU 评测镜像内使用 /data/evalscope-venv。Agent 可在可选 context.evalscope_install 中传 python、venv、version、upgrade、dry_run、help；完整参数、来源摘要和依赖见[共用环境安装契约](evalscope-installation.md)。AISBench 与该对象同时提供时拒绝，不切换后端。

只有退出码 0、success 且返回环境与配置一致才就绪；记录实际 Python、EvalScope 版本和 CLI，精度请求不另查 latest。帮助或预览返回 not_run 并停止业务执行。超时、失败或结果不一致保留日志，不自动重试或清理部分安装，独立资产步骤继续。

续接省略安装配置时继承原基础 Python/venv，首次成功后固定实际 EvalScope 版本；操作开关不继承。普通续接核对成功回执绑定的解释器、venv、版本和 CLI 后复用环境。显式换环境要求新 run-id，不修改原绑定；确认实际环境变化则使绑定永久失效，不先安装恢复旧版本。未知探测失败保留绑定和诊断。历史原版安装回执只有一致的请求/成功结果/绑定才能恢复选择，更早 selection 或证据不足须新任务。精度 API、配置、数据、tokenizer、服务和原生结果仍在各消费者核验，perf 帮助通过不能替代这些检查。

本地模型解析与评测环境独立。完整本地权重不要求 ModelScope/Hugging Face SDK；远程解析明确报告缺少资产 SDK 时才另建 SDK 环境，不向共享评测环境补装资产 SDK。资产 SDK 与评测回执分别记录；未知 SDK 错误仍阻塞。

同名容器的观察明确为 `status=exited` 且 `running=false` 时，自动通过 verify-agent 公开入口再次核对完整 container_id/image_id/started_at、名称和退出状态，按完整 CID 非强制删除，再继续正常重建，无需额外用户授权。身份或状态变化、删除失败均阻塞，不改用强制删除。其他状态仍须显示精确身份并取得删除重建授权；详见[同名容器替换](customer-observations.md#同名容器替换)。

`available_npu_devices` 限定候选设备。省略时按[完整设备观察](customer-observations.md#默认设备池)发现候选池，显式填写时仅在所列设备中选择。流程结合权重、上下文、KV 布局、运行开销和版本支持的 TP 优先选满足容量的空闲组合，容量不足时再评估[共享部署](customer-observations.md#空闲优先与共享部署)。设备观察不完整、零设备或容量不足时阻塞。部署入口在启动前再次核对实际设备。

服务地址由内部部署策略生成：监听本机 `127.0.0.1`，从端口 `8000` 起逐个检查空闲端口，到 65535 仍不可用则阻塞。实际 host/port 写入冻结请求及交付文件，不再属于客户 JSON 或 prompt_fields。


## 精度方案

普通精度测试默认 `eval_batch_size=1`。启用 `accuracy.continuous_batching` 后，EvalScope 的 `eval_batch_size` 取 `max_in_flight`，传入 `{}` 时取 2。其余生成和评分条件为 few_shot_num=0、temperature=0、top_p=1、seed=42，max_tokens 取 accuracy.max_output_tokens（默认 8192），stream=false、n=1、retries=1、model_args.max_retries=0、rule judge。支持 enable_thinking 时关闭，不支持时记录能力。用原生 loader 得到实际样本并以本模型 tokenizer 计算 prompt 长度；上下文不足明确阻塞，保留原输入和任务声明的输出预算。

每个数据集/子集生成独立评测项，使用真实原文件前 min(N,行数) 或全部样本身份。不得自改原生模板、答案解析或评分器。多个数据集完整汇总，同一数据集的子集在条件相同后合并到交付对象。输入端重复数据集名称拒绝。

未知数据源由 Agent 查找官方发布与当前固定工具的原生 adapter，补齐配方及证据；实际来源存在歧义才询问。仍保留现有标准文本 adapter、原始 JSON/JSONL/CSV 及规则评分能力边界；超出已实现原生映射的任务明确阻塞，不能转换数据或伪造样本映射以绕过核验。

显式 AISBench 在执行前告知三文件交付暂不支持；可生成其原生配置并执行精度，不能自动改成 EvalScope。其最终客户回执 `delivery_supported=false`、完整交付 blocked，原精度结果保留。

## 自动负载 customer-baseline-v1

输入和输出各最多 1024 tokens，二者之和不超过实际服务上下文。并发为 1、2、4……，上限为 min(64、max_num_seqs、该负载 KV 可用 token 容量除以总 token 数)，仅单并发可行时为 [1]。KV 采用固定架构和当前硬件的保守预算，实际服务参数不得小于计划上限；Agent 应据服务证据收紧估算，不能把设备张数直接作为并发。

请求数=max(32,4×最大并发)，预热=min(8,最大并发)，seed=42，enable_thinking=false，ignore_eos=true，单请求超时600秒、单轮3600秒。运行指标按真实可用性开启，采样1秒、采集超时10秒。配方及容量依据保存在内部冻结观察和分配回执；这些是初始负载参数，不证明性能最优或目标达标。

## 输出与恢复

```text
work-root/run-id/
├── customer-workflow/                 # 内部冻结请求、尝试台账、独立导出回执
└── deliverables/
    ├── benchmark_plan.json
    ├── accuracy_plan.json
    └── deployment.json
```

候选来自真实完整 entry、部署 argv、有效 EvalScope 冻结配置及实际数据身份。deployment.model_path 的实际字段为 server.model_path，使用运行载体路径；tokenizer 和数据路径在其消费主机核验。evaluation.model_path 是服务调用名称。CANN 路径在绑定当前 API 进程的命名空间检查，不用宿主机同名目录代替。

全部校验后原子重命名整个交付目录，独立 export-manifest.json 标记 ready 后才能 completed。已有同内容三文件可幂等复用；不同内容拒绝覆盖。写入失败不交付半套；若目录已发布但回执失败，不能宣告成功，续接导出重新核验并补成独立回执。

`--resume` 绑定原 task.json、run-id 与原回执。通常要求输入文件摘要一致。可在原路径补填、移除或修改 `accuracy.tensor_alignment` 的容差，并更新 `context.task_source` 摘要。已交付三文件且已有单题 Token 报告时，可复用已核验的上游报告并刷新诊断请求。同一题的首差证据可用于生成新的 NPU/CPU 诊断请求。

进入常规准备时，已准备文件重新核对摘要，已执行配方冻结，环境继承原选择。已有成功安装回执的普通续接只核对实际 Python、CLI 和 EvalScope 版本绑定。迁移和评测原始引用均保留；有效评测通过公开 analyze 只读复核后复用。导出重试不部署、不重新评测；发布前仍重新核验完整来源。

退出码：0=计划/安装帮助/安装预览有效或完整交付完成；2=客户字段/顶层引用错误；3=依赖、人工决策、语义复核、AISBench 交付边界或其他未完成；1=执行/证据失败或取消。以 status、steps 和独立回执共同判断，计划 not_run 不表示执行成功。资源状态以原始 verify 回执及本次观察为准，历史 retained 不等于当前存活。

客户汇报使用 `alignment_summary.summary`，首句给出执行与任务质量结果，再按层列出已定界范围、差异及证据缺口。自动化确认任务质量达标时，检查 `task_quality_conclusion.precision_target` 是否为 `pass`。[客户回执中的三层对齐摘要](task-quality.md#客户回执中的三层对齐摘要)
