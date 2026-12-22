# msProbe 运行时采集工具

本工具属于 `verify-agent`，直接消费部署验证交接。调用方可以是自己的 Python 程序；无需 GPU 基线、数据集、EvalScope 或 AISBench。完整请求约束见[公开契约](contract.md#msprobe-采集准备)。它提供采集和反查，不判定模型精度是否达标。

## 输入、输出和执行位置

| 环节 | 必需输入 | 可交给下一环节的输出 |
| --- | --- | --- |
| `verify` 准备并启动 | 原部署请求 + `worker_capture`，已声明可写输出路径 | 验证报告、最终部署交接、采集准备回执和配置摘要 |
| `capture-session check`（Qwen3-14B attention 重放） | 部署报告 `source={path,sha256}`、`profile="attention_replay"` | 核对单卡同步 Eager、实际 worker PID、MindIE MemoryWatchpoint 和逐层 KV 写挂点。成功交付调度证据及 `attention_replay.hooks`；阻塞时返回退出码 3 和原因，无需租约 |
| `capture-session check`（单题 Token 预测） | 部署验证报告 `source={path,sha256}`、`profile="token_prediction"` | `completed` 附引擎和各 rank 的调度证据，或 `blocked` 附原因。此步无需租约 |
| `capture-session begin` | 验证报告 `{path,sha256}`、调用控制进程 `owner_pid` | 不可变 `session={path,sha256}`；持久租约 |
| `capture-session arm` | session 引用。单请求在顶层填写 `sample_key`、`native_id` 和唯一 `trace_id`。批次在 `requests[]` 中逐成员填写这三个字段 | 单请求返回活动目录，批次返回 `group_id` 与成员 trace 列表 |
| 调用模型 | 每个成员发送带自己 `X-Precision-Trace` 的真实请求 | 调用方保存的原始 HTTP JSON 请求、JSON 或 SSE 响应字节及摘要 |
| `capture-session seal` | session 引用、trace_id、`http.request/response` 摘要引用 | 该请求的 `receipt={path,sha256}`。异步结果尚待归档时返回 `pending` 和待完成的 `forward_ids` |
| `capture-session end` | session 引用 | 封存清单、释放本次租约；模型服务继续原生命周期 |
| `capture-read` | 采集回执、`request_id=trace_id`，按零基 `output_index` 查输出；全程回执也可按 `forward_id` 或零基 `prompt_position` 查前向，或用 `view=timeline` 列出时间线 | 所选前向的输入位置、调用和文件索引，以及适用的输出预测与缓存快照 |

所有动作通过同一个 `scripts/verify.py`，保留 `--request --work-root --run-id --plan`。`--plan` 只做静态检查，不验证来源材料、进程或设备。真实调用在部署的 Linux 宿主侧执行；Docker 使用已有显式可写 bind mount，配置同时记录宿主路径与容器路径。调用方与运行材料必须在同一可见路径空间；不存在自动 SSH 或跨机文件传输。

会话使用自有且状态为 `retained` 的服务。默认逐条采集。独立采集多个登记的文本请求时，使用单卡 Eager 的[批次会话](#查询同一次前向中的多个请求)。同步 Eager 文本 greedy 支持单卡和单机多卡纯张量并行，单卡或单机纯 TP 图服务在同步调度、单请求和冷前缀条件下支持[逐响应重放与定点采集](#按实际-http-响应查询图重放)。单图、SSE 与固定 seed 采样的联合数值采集已有双卡同步 Eager 实测。文本图服务也可凭完整 SSE 响应的 ID 核实各 rank 重放。完整总 Skill 资源必须可访问，既有共享设备合同是依赖；单独复制 `capture/` 不足以部署。自有部署会在服务 Python 中[准备缺失的调试包](contract.md#调试依赖自动准备)。开始会话时核对适配器源码、目标 vLLM/vLLM-Ascend 源码及挂点。`prepared` 仅证明准备成功，开始会话还需实际 worker、engine、frontend 就绪记录及当前服务身份。

## 无评测器的会话调用

以下是操作请求的形状。将摘要引用替换为实际文件的字节 SHA256；所有输出均放在包外。begin 中 `owner_pid` 是持续存活的调用控制进程 PID。控制进程直接启动每次 CLI 子进程，不能用一个即将退出的中间命令冒充持有者。

```json
{"operation":"begin","source":{"path":"/work/deploy/verification-manifest.json","sha256":"<验证报告摘要>"},"owner_pid":12345}
```

保存标准输出的 `session` 引用，后续操作的 source 指向它，而不是部署报告。

```json
{"operation":"arm","source":{"path":"/work/capture/capture-session.json","sha256":"<session摘要>"},"sample_key":"my-sample-37","native_id":37,"trace_id":"trace-37"}
```

调用方发送一次请求，带上述 trace 头；保存原始 JSON 请求和响应字节。前端观察实际请求 ID、响应 ID，InputProcessor 再观察引擎真实内部 ID，允许内部追加随机后缀。不能以返回文本或自行拼接的 `cmpl-*` 作为关联依据。

```json
{"operation":"seal","source":{"path":"/work/capture/capture-session.json","sha256":"<session摘要>"},"trace_id":"trace-37","http":{"request":{"path":"/work/http/request.raw","sha256":"<请求字节摘要>"},"response":{"path":"/work/http/response.raw","sha256":"<响应字节摘要>"}}}
```

seal 不重发推理。成功后用相同 session 调用 `operation=end`；多题调用方逐题 arm、发送、seal，最后 end。`status` 只查询租约状态。控制请求成功返回 0，形状无效 2，运行或证据失败 1。活动请求失败时保留证据；end 对实际尚未结束的请求拒绝释放租约，防止混入后续采集。工具不自动清理其他持有者或失活租约。

单卡同步 Eager 的 `capture-one` 会发送两次请求，分别关闭和开启采集。单次实际请求或多卡采集使用 `capture-session`。

## 查询同一次前向中的多个请求

在自有单卡服务上使用 Model Runner V1、Eager、BF16、冷前缀和至少两个并发序列。完成 `begin` 后，一次登记所有成员。

```json
{"operation":"arm","source":{"path":"/work/capture/capture-session.json","sha256":"<session摘要>"},"profile":"batch_identity","requests":[{"trace_id":"trace-a","sample_key":"short","native_id":1},{"trace_id":"trace-b","sample_key":"long","native_id":2}]}
```

收到 `group_id` 后并发发送文本请求。每条请求使用自己的 `X-Precision-Trace`，显式设置 `temperature=0`、`return_token_ids=true`，使用单输出、非流式响应。用各自的原始 HTTP 请求、响应和 trace 独立 `seal`。最后一个成员封存后可登记下一组。所有请求结束后用 `end` 释放会话。

用每个成员自己的回执与 `request_id` 执行 `capture-read`。选 `view="timeline"` 列出每个实际前向，选 `prompt_position`、`output_index` 或 `forward_id` 查看该成员的一步。两条回执中相同的 `forward_id` 表示同一次模型前向。`batch_row` 是本步 worker 请求行，`token_range` 是打平输入的左闭右开区间，`sample_row` 是输出对象里的采样行。无输出块的 `output_index` 为 null。缺 worker 记录或同批出现未登记请求时，回执以 `incomplete` 列出对应的前向。`batch_identity` 只保存这些身份与位置记录。需要张量原值时，选择下面的 `batch_joint`。

### 批次的联合数值采集

worker 就绪回执的 `batch_joint=true` 表示支持该服务的批次数值采集。在同一 `capture-session` 中将 arm 的 `profile` 设为 `batch_joint`。单独使用此 profile 保存 msProbe 原件和每个成员的全词表 logits。服务配置了 `worker_capture.decode_cache.layer_scope="all"` 时，arm 可增加 `"cache_capture":{"mode":"full_request","max_request_snapshot_bytes":1073741824}`，同时保存各成员的层输入输出和后端状态。每个成员单独占用请求预算，同一物理前向共用服务的 `max_snapshot_bytes`。msProbe 原件由同批成员共用一次，磁盘需另外计量。

例如 A 占用 Token 行 `[0,1)` 做 decode，B 占用 `[1,4)` 继续 prefill。两者的回执使用同一个 `forward_id`。A 的 logits 取实际 batch 行，B 没有输出时可以按 prompt 位置查回该前向。相同 Token ID 不参与行号推断。

| 查询字段 | 返回内容 |
|---|---|
| `view="timeline"` | 当前成员各次前向的阶段、位置、输出序号、原值完整性与落盘计数。带 `shared` 的字节数和耗时按物理前向计一次 |
| `output_index` 或 `forward_id` 加 `layer_index` | 该层实际 msProbe 调用和参数清单。已核对的 Llama、Qwen3.5 和 DeepSeek-V2 文本层边界标出成员轴与行区间。模块实际登记的 `parameters` 标为共享参数。普通注意力 QKV 投影内的直接 `Functional.linear` 按实际父调用与输入输出形状识别成员激活及共享权重，归属未知的算子参数标为 `batch_only` |
| 同上加 `native_tensor={"call":"<实际调用名>","argument":["output",0]}` | 在查询工作目录导出该成员的连续原 dtype 字节。显式选择共享参数时导出完整权重或偏置，返回形状、SHA256 和原件摘要。参数路径从上一项的清单取得 |
| 同上加 `cache_snapshot` | 取回本成员实际缓存快照和对应写入或读取计划。普通注意力可选 `key.after` 等，GDN 可选 `conv.before`、`ssm.after` 等，MLA 可选 `mla.latent.after`、`mla.rope.after` 等 |

每个成员用自己的 HTTP 原件独立 seal。读取时，选择器须属于回执登记的成员。观察失败、预算不足和原件摘要变化会报告 `incomplete`，可另选同一前向的完好文件。运行时配置和设备证据见仓库采集记录。

### 多个前向同时在途

在服务 argv 显式设置 `--async-scheduling`，使用 `worker_capture.adapter="msprobe_pytorch_eager"`。就绪回执会核对实际引擎队列、执行器和 worker，记录 `synchronous=false` 与 `async_queue`。在这个服务中 arm 使用 `batch_identity` 或 `batch_joint`，HTTP 与查询方式同上。

假设 F0 和 F1 均已提交，F1 的结果先就绪。查询 A 的 `output_index=1` 使用引擎实际接受该 Token 的前向。该前向持有自己的采样对象和请求行映射。在 `batch_joint` 模式下，每次物理前向独占一个 msProbe step，沿用 `async_dump=false`，原生窗口在本次 `compute_logits` 后关闭。A 和 B 分别按自己的 Token 行区间读取该 step 的原件。启用全程缓存观察后，按各成员实际槽位或状态行冻结原 dtype 字节，磁盘写入完成后发布该前向的数值清单。无输出的 prefill 块可按成员的 `prompt_position` 查询。已丢弃的候选可按 `forward_id` 查到原因，`output_index` 为空。

时间线的 `async_events` 提供同机单调时钟纳秒值。 `submitted_ns` 记录执行器返回提交句柄的时刻，`ready_ns` 记录 worker 取到该次采样结果的时刻，`retired_ns` 记录引擎处理完结果的时刻，`batch_joint` 另用 `archived_ns` 记录该次前向的数值归档时间。当提交新前向时旧 Future 仍在队列中，且新提交早于旧结果就绪，`overlaps` 才列出旧前向。如果另一个成员的结果此时尚未发布，`overlap_unconfirmed` 保留待核实的前向，该成员可先独立封存。该字段证明两个执行请求同时在途；同批有两条请求或设备算子是否同时运行分别有自己的证据。

若前端已结束，但该成员仍有结果或数值待归档，`seal` 返回 `pending` 和具体 `forward_ids`。保留原 HTTP 文件，稍后用同一参数再次 seal。引擎确认中止且前端已结束的成员可用已保存的空响应或错误响应封存，回执标记 `delivery="cancelled"`。时间线仅给引擎实际接受的输出编号。若固定版本引擎实际发送 `ENGINE_CORE_DEAD`，工具核对 arm 时的进程身份和前端结束记录；有对应错误或空响应的成员以 `inference_status="failed"` 封存，仍可按 `forward_id` 查看已生成的证据和缺项。

## 仅采集单题的 Token 预测

在准备了 `worker_capture.adapter="msprobe_pytorch_eager"` 的自有单卡或单机纯 TP 服务上，先用部署验证报告执行 `check`。客户 `token-run` 在首题前自动执行这一步。

```json
{"operation":"check","source":{"path":"/work/deploy/verification-report.json","sha256":"<部署报告摘要>"},"profile":"token_prediction"}
```

每个 worker 须支持 `token_prediction`。引擎的 `async_scheduling` 与各 rank 的 `use_async_scheduling` 须符合部署的采集策略。默认及显式同步均要求 `false`，受控混批的 `async` 要求 `true`。图服务另须核实申请模式及各 rank 的重放，见[逐响应图回执](#按实际-http-响应查询图重放)。若返回 `blocked`，按 `reason` 检查引擎或对应 rank。旧部署缺少调度回执时，需要用当前适配器重新部署才能采集新题。历史采集结果仍可离线读取。[会话契约](contract.md#正式评测采集会话)

检查通过后，调用 `capture-session begin` 取得租约。每题发送推理请求前执行以下 `arm`，再次核对实际进程身份和调度模式。字符串或整数 `sample_key` 用作跨端样本 ID。

```json
{"operation":"arm","source":{"path":"/work/session/capture-session.json","sha256":"<会话摘要>"},"sample_key":37,"native_id":37,"trace_id":"test-37","profile":"token_prediction"}
```

发送本题唯一的文本请求时设置 `X-Precision-Trace: test-37`，正文显式包含 `temperature=0` 和 `return_token_ids=true`，使用单输出、非流式响应。保存实际发送和接收的 HTTP 正文字节，按原会话协议 seal。服务前端核对请求原件摘要，采集端将采样位置、实际输入、worker 候选、调度器接受 ID 和最终返回逐步配对。worker 按原始分数和选词前分数各自出现的时机暂存一行。runner 返回实际输出 ID 后写入对应的两份向量，无输出的分块 prefill 只保留前向记录。此次 arm 无需声明缓存配置。结束后使用 `capture-session end` 释放租约。

seal 返回 `token_sample={path,sha256}`。该回执引用的单题 JSON 给出 `sample_id`、`prompt_token_ids`、`output_token_ids`、`stop_reason`、`raw_logits` 和 `processed_probs`。后两项每步各含一条 `{path,sha256,dtype,size}`，其中 path 是相对于样本文件的小端二进制向量路径，size 是词表大小。原始 logits 按实际 dtype 保存。贪心路径直接以分数选词，采集端将真实 argmax 前的选词分数在 CPU 上用 FP64 Softmax 转为比较所需的概率。搬运样本时连同向量一起保留相对路径。stop_reason 记录服务返回的结束原因。长度截断为 length，明确的停止 Token 或字符串分别编码为 stop_token:<id> 和 stop_string:<text>。服务只给出 stop 且无具体触发项时记 unknown_stop。采集回执保留原始 finish_reason 和 stop_trigger。

单卡和单机纯 TP 都可在首个实际出词的前向上观察标准稠密线性层与 RMSNorm。能核实请求、前向和设备身份时，样本中的 `observed_inventory` 引用该次实测清单，`topology` 给出物理卡顺序。无法核实清单时，Token 预测仍可交付。第三遍可采用已复核的双端映射。

## 仅采集对齐计划指定的张量和算子

第三遍取证使用同一题的完整原生生成请求。在单卡或单机纯 TP 同步 Eager、单请求文本 greedy 服务上，worker 就绪记录须含 `tensor_alignment=true`。会话通过 `begin` 建立后，在转发原始评测请求前设置以下 arm。

```json
{"operation":"arm","source":{"path":"/work/session/capture-session.json","sha256":"<会话摘要>"},"sample_key":37,"native_id":37,"trace_id":"tensor-37","profile":"tensor_alignment","tensor_plan":{"path":"/work/plans/sample-37.json","sha256":"<计划摘要>"}}
```

`tensor-plan-v1` 按子集和样本 ID 选择一个从 1 起算的输出位置 `p`，冻结实际 prompt、截至 `p-1` 的 Token、模型身份和两端 `torch/vllm/msprobe` 的安装包版本。arm 将计划原件存入运行时共享挂载。worker 用进程内的软件版本和调度器的内部请求 ID、累计输出、有效输入 ID、位置及 logits 行定位目标前向。首个输出对应最后一个 prefill 块。后续位置在同一请求继续 decode。其他前向保留调度元数据，预测向量只为实际返回目标 Token 的前向落盘。生产链路在 `verify-agent-plus tensor-run` 以原生质量评测协议校验部署和权重文件身份，独立 arm 只绑定调用方给出的模型身份及本次部署回执。

`calls` 逐项声明真实模块路径或 msProbe 注册 API 名、直接所属模块、模块内零基 `occurrence`，以及两端的输入、权重、状态、输出槽位。运行时在框架原生回调内筛选，支持 `input_args`、`input_kwargs`、模块 `parameters`、`output` 及原地操作的 `post_input_args/post_input_kwargs`。有效区可用 `capture_slice={"axis":0,"start":1,"stop":2}` 指定半开区间，先切片再向主机拷贝。数值标量存为 0 维张量。其他张量不会出现在此定向配置的 dump 中。捕获范围覆盖模块和已注册框架 API。融合的内部计算需要存在可选择的实际边界。

seal 返回 `tensor_bundle={path,sha256}`。包内张量、两份预测向量和原生调用索引使用相对路径及 SHA256。每个张量可反查实际调用名、父模块、调用次序、参数路径、shape、dtype 及已采切片；原生索引绑定 trace、目标前向、输入位置、预测行、rank 和实测软件版本。缺少计划槽位时，seal 返回 `status=incomplete`、退出码 1，并封存已取得的张量。校验失败或发现额外张量文件时，不签发可比较的结果包。本模式的主机回归覆盖真实 msProbe CPU 采集器及模拟的会话回执，NPU 结果以目标部署的实际采集包为准。

## 从第二个输出 Token 回查

```json
{"source":{"path":"/work/runtime/request-uuid/capture-receipt.json","sha256":"<采集回执摘要>"},"request_id":"trace-37","output_index":1,"layer":"model.layers.1","api":"Torch.add","occurrence":1}
```

使用 `--action capture-read`。prompt 为 `[11,22,33]`、输出为 `[71,92]` 时，第二个输出为 92，实际前文为 `[11,22,33,71]`，decode 消费 71、绝对位置为 3。查询返回这一前向的 `forward_id`、msProbe step、rank、输入行、原始全词表 logits、应用选词规则后的全词表分数、sampler 候选与引擎最终接受值。两份分数独立保存；最终值按调度器接受结果关联，不能只看 argmax 猜测实际输出。

不传 layer/api 时返回该前向的全部已索引调用；layer 可选择实际模块名，包括 embedding、norm 和 lm_head。同层同 API 多次调用用零基 occurrence 区分。每个调用保留父调用、参数位置、shape、dtype、张量文件和 SHA256；布局可确定时记录 Token 切片，否则引用完整张量。共享权重按完整张量引用。原生 .pt 文件可在具有 PyTorch 的读取环境用 `torch.load(path, map_location="cpu", weights_only=True)` 打开；反查工具自身只校验张量文件字节及元数据，不加载张量 SDK。

原生记录中的 `None`、空列表和空字典按实际参数位置保存在 `values`；赋值或 kernel 启动 API 可以没有张量返回值。这些记录不提供额外的写回后张量。缺少输出字段或输出结构无法解析仍报错，输入侧的标量值不能代替输出证据。

每个已开启前向都有 begin/end，分段 prefill 未输出 Token 的前向也核对文件覆盖。全部层指本次文本路径实际执行的模块；算子范围为 msProbe 注册且实际调用的 API，不包含未执行视觉分支、未注册扩展内部或设备 kernel 内部。覆盖清单只能证明这一范围完整。

离线反查不要求服务在线，但必须保留回执引用的配置、角色就绪记录、HTTP 原件、向量、原生元数据及张量文件原路径与原字节。修改部署准备、配置、采集回执、预测向量或张量后不得沿用旧摘要。提前 EOS 可以封存实际短输出；缺少第二个 Token 时查询失败，不制造预测。

## 从一次 decode 回查层缓存

在自有 V1 同步 Eager 服务中，部署请求的 `worker_capture.decode_cache` 接受正整数 `max_snapshot_bytes` 和可选 `layer_scope`。全层范围为 `all`，也是当前缺省值。`legacy_pair` 保留原 Qwen 两层现场协议和文件布局。未声明 `decode_cache` 时走原 msProbe 链路。实际 worker 使用 mindie-debugger 0.1.4。

模型加载后，`worker.json` 的 `architecture` 给出文本层栈、逐层路径、声明类型、实际类与子模块、状态后端和可读的 `diagram`。其他独立栈列入 `other_stacks`。静态预检的 `declared_stacks` 来自原配置。配置数量冲突、候选栈歧义或共享逻辑层无法唯一归属时报告原因。下列示例使用 Qwen 的层号，换模型无需修改挂点路径。

1. `arm` 指定 `cache_output_index=1`，选择生成第二个输出 Token 的 decode。它消费第一个输出 Token。其余会话步骤与普通采集一致。
2. `capture-read` 提交 `source` 回执引用、`request_id` 和 `output_index=1`。结果含 `architecture`、msProbe 调用和 `decode_cache.layers`。每层列出状态、实际调用和错误，未识别状态会标记不完整。完整性覆盖当前文本解码栈。
3. 加入 `layer_index=63` 或 `layer="完整模块路径"`、`cache_snapshot="key.after"` 读指定普通注意力层完整写后 K；`value.after` 读 V。`key.input/value.input` 为待写入值。半开读槽区间来自 FIA 有效块表和长度，写槽来自算子实参。
4. 使用 GDN 层的层号和 `conv.before/after`、`ssm.before/after` 中的具体名称读两种状态。`cache_snapshot="input"` 或 `"output"` 读逻辑层入口首个浮点激活（优先 hidden_states）或出口首个浮点张量；msProbe 另保存其实际支持的其他张量。重复调用可传零基 `occurrence`，多个状态模块可用完整子模块路径消除歧义。
5. 每份数值文件保留原 dtype、shape、SHA256 和预览。读全量数据时用该快照的 `values`；只查询概览时使用文件引用。工作目录应位于有足够剩余空间的文件系统。按 27B 两个代表层的实测尺寸外推，单次 64 层状态快照约 294 MiB，另需边界激活、msProbe 文件及元数据空间。预算为整次 forward 共用。缺层、超预算或未适配的后端使缓存验收为 incomplete，仍可读取已完成层和独立的 msProbe 证据。

单步缓存观测使用单 rank。旧回执保留 `decode_cache.attention/gdn/snapshots` 布局和原查询方式。全层回执使用 `decode_cache.format=2`，按 `layers[].invocations[].states[]` 保存各次算子实参和快照，边界在 `invocations[].boundary`。调度计划继续按同一 `schedule_id/forward_id` 核对。其他执行模式的查询分别见[多卡全程采集](#单机张量并行联合采集)和[单卡图重放](#单卡-aclgraph-文本请求)。

## 从完整请求回查每次前向

在上述部署配置中使用 `layer_scope=all`（默认）。下例在原有 arm 请求中追加一个字段。部署的 `max_snapshot_bytes` 仍是单次前向所有层共同使用的预算。请求总预算跨前向累计，两者均以原始快照字节计。

```json
{"cache_capture":{"mode":"full_request","max_request_snapshot_bytes":6442450944}}
```

以下为 V1 同步 Eager 文本 greedy 的全程配置，要求冷前缀、单请求、单卡或单机多卡纯张量并行。图服务的全程配置见[单卡 ACLGraph 文本请求](#单卡-aclgraph-文本请求)。全程模式使用 `cache_capture`。单卡 Eager 还可用 `cache_output_index` 选择单次 decode，一次 arm 只选其一。两项都省略即可仅启用 msProbe 作为对照。保存原始 HTTP 请求与响应并 seal 后，使用同一份 `source` 和 `request_id`，在 capture-read 请求中选择一种定位方式。

| 想查的内容 | 在请求中加入的字段 |
| --- | --- |
| 所有真实前向、输入位置、接受输出及两套采集量 | `"view":"timeline"` |
| 一个具体前向的调用和缓存 | `"forward_id":"<时间线中的32位十六进制标识>"` |
| 消费某个 prompt 位置的前向，以及第 0 层卷积状态写后原值 | `"prompt_position":0,"layer_index":0,"cache_snapshot":"conv.after"`（有 GDN 的模型） |
| 产生第二个输出的前向，以及普通注意力的写后 K | `"output_index":1,"layer_index":3,"cache_snapshot":"key.after"`（示例为 Qwen） |

位置与输出序号均从零开始。若 4 个输入分成 2+2 两块并生成 3 个 Token，第一块的位置区间是 [0,2)，其 `output_index` 为空；第二块 [2,4) 产生输出 0；后续两次 decode 分别消费输出 0 和 1，产生输出 1 和 2。最后一个产生的 Token 没有再被送入模型时，时间线在产生它的那一行结束。无输出块仍有独立的 msProbe step、rank、层调用与缓存文件。查询无输出块时只返回该前向的证据。

普通注意力按实际位置顺序保存多槽 `key.input/value.input` 和 `key.after/value.after`。读计划说明数据来自本轮输入 K/V 或物理分页缓存，后者给出有效块和槽区间。分块预填充记录各位置的因果上界。GDN 的 `conv.before/after` 与 `ssm.before/after` 对应物理状态行。走分块递归算子时另存 `ssm.initial`，并记录本次实际采用清零初态或既有状态，以及块终态与缓存写回的核对结果。融合算子内部每个位置的状态无法从块首尾推导。后端把单 Token 末块送进更新快路径时，时间线仍按 prompt 位置显示为 prefill，状态记录保留实际算子。

时间线中的 `capture_totals` 汇总原生 msProbe step 目录的文件字节、缓存原始快照字节、msProbe 活跃窗口秒数和缓存观察秒数。msProbe 活跃窗口包含模型计算和缓存观察，两段时间会重叠。原生 msProbe 文件、索引、HTTP 和其他元数据另占空间。超预算或缺少已适配挂点时，查看 `cache_status=incomplete` 和前向的 `errors`。`missing_layers` 列出没有记录调用的层；部分采集的调用以 `missing_boundary` 和 `states[].missing_snapshots` 列出缺少的数值。已保存的部分和独立 msProbe 证据仍可回查。定点查询复验所选前向的原始文件，某一前向的损坏不会阻断其他完好前向的数值查询。


### 单卡同步 Eager 的 MLA 缓存

全层模式按实际加载的缓存实现选择普通注意力、GDN 或 MLA 的观察点。每个状态有调度地址 `address`、持有缓存的已加载模块 `module`、后端类 `backend`。MLA 的 `msprobe_module` 指向实际调用融合实现的外层模块。未识别的后端或未通过源码检查的层在回执中保留原因及其可读的边界证据。

Ascend MLA 目前支持未量化 BF16、PA 布局、128 Token 物理块、单卡 V1 Eager。沿用 `cache_capture.mode=full_request` 和现有请求预算，按 `output_index`、`forward_id` 或 `prompt_position` 选择本次前向，再指定 `layer_index` 与以下快照名称。

| 快照 | 取值位置 |
|---|---|
| `mla.projection.input` | 融合写入算子的原始联合输入，保留归一化与位置旋转前的值 |
| `mla.latent.after`、`mla.rope.after` | 按实际槽号从物理缓存取回的压缩 KV 和位置分量，每行对应本前向的一个有效输入位置 |
| `mla.latent.output`、`mla.rope.output` | prefill 融合写入算子显式返回的两种分量，可逐字节与同位置写后值核对 |

例如 DeepSeek 第二个输出可用 `output_index=1,layer_index=0,cache_snapshot=mla.latent.after`。同一层调用下的 `event` 给出调度预期写槽、元数据槽号及融合算子实收槽号。`backend_path=prefill` 时，`current` 记录本块 FIA 的有效长度和因果掩码，`history` 分次记录已有缓存的起点、长度、物理块和对应 FIA 调用。冷启动时历史列表为空。`backend_path=decode` 时，`decode` 记录分页注意力实收的块表、块长和有效 KV 长度。完整层回执的 `read_ranges` 给出按实参还原的逻辑半开区间。读取物理缓存时同时列出每页有效槽区间，读取本块输入时列出每行的因果截止位置。原始数值文件来自写入边界。指定层和 MLA 快照时，`native_recheck` 报告本次复核的 msProbe 模块、状态及缺失调用。某一分量或原生文件损坏时，仍可查询本层完整的缓存分量。

### 跨请求前缀缓存命中

在启用 `--enable-prefix-caching` 的单卡同步 Eager 文本服务上，先确认 worker 就绪回执的 `decode_cache.prefix_reuse=true`。在同一次 `capture-session begin` 和 `end` 之间，依次对请求 A、B 分别 arm、发送、seal。两次 arm 均使用独立 `trace_id`，并在已有全程预算上加 `"prefix_reuse":true`。可在该对象内加 `"observe_values":false` 做对照，此时保存调度、真实前向及 msProbe 原件。

`capture-read view=timeline` 的 `prefix_reuse` 给出命中 Token 数、worker 首个实际位置、已验证来源的 Token 数和缺项。对于命中长度 H，按 `prompt_position=H-1` 查询会得到 `kind=reused_prefix`。其中 `sources` 记录生产请求、生产前向、缓存驻留身份、逐层分量和比较过的字节区间。`source_file` 和 `consumer_file` 引用各自的原始文件。普通注意力选择 `key.after`、`value.after`，GDN 选择 `conv.before`、`ssm.before`，MLA 选择 `mla.latent.after`、`mla.rope.after`。GDN 记录的是命中边界上的检查点，适用范围内的多个位置可指向同一检查点。

从 `prompt_position=H` 开始查询 B 的真实前向。按 `output_index` 仍返回产生该输出的 B 前向。若命中块来自未采集请求，`hit_tokens` 仍是引擎实测值，联合回执以 `incomplete` 列出未验证来源。生产文件被移除后，消费请求已保存的后缀原值可独立读取。

## 单机张量并行联合采集

在部署请求的 `npu.devices` 中填写所选物理 NPU 列表，将 `--tensor-parallel-size` 设为列表长度。使用 Model Runner V1、同步 Eager、单机 `mp` executor 和一个请求，其他并行维度为 1。启动时核对进程实际加入的 HCCL 组、可见设备与物理卡。四卡和八卡已通过离线契约验证，通信、真实模型分片和 NPU 原值仍待对应规模的实机验证。

例如 `npu.devices=[7,3,0,4]` 配 `--tensor-parallel-size 4`。组内 rank 的范围是 0 至 3，回执中的 `physical_id` 标识实际物理卡。用 `capture-session` 登记真实请求，按需在 `arm` 加上 `cache_capture.mode=full_request`。每个输出只关联一次引擎接受结果。

### 单机 TP=2 联合采集

下表以已有实机记录的双卡配置示例。相同查询也适用于其他卡数，指定 `rank` 时须选该次回执中的组内编号。

时间线的一行表示一次调度且记录每个 worker 实际执行的证据。同一前向的所有 rank 共享 `forward_id`，各自的 `step`、`rank`、层调用、缓存地址和张量文件独立保存。通过 `capture-read` 给出 `source` 和 `request_id` 后，可使用下列字段。

| 查询目的 | 选择字段 |
|---|---|
| 两卡在每次前向的覆盖情况 | `"view":"timeline"` |
| 产生第二个输出时的两卡索引 | `"output_index":1` |
| 卡上第 3 层写后 K 的完整原值 | `"output_index":1,"rank":1,"layer_index":3,"cache_snapshot":"key.after"` |
| 第一块 prompt 的 GDN 卷积更新前值 | `"prompt_position":0,"rank":0,"layer_index":0,"cache_snapshot":"conv.before"` |

输入分块可以没有输出。选定 rank 的读取会检查原生目录、文件摘要、层结构与前向身份，返回该卡本地形状和数据。可证明的 head 分片记录在 `state_shards`。缺少成员、错位或损坏按 rank 标记 `incomplete`，可继续读取完好分片。单前向和请求总快照预算分别在所有参与 rank 间均分；若有余数，从 rank 0 起依次各多分一个字节。msProbe 用量另外统计。`capture_totals.by_rank` 记录每卡用量及观测秒数，`request_wall_seconds` 记录一次请求的实际经过时间。

## 当前采集边界

| 方面 | 当前行为与未覆盖范围 |
| --- | --- |
| 请求与输出范围 | 默认会话逐条采集。单卡 Eager 的 batch_identity 可追踪同批多个文本请求的实际 Token 行与接受结果，batch_joint 还可取回已适配的成员张量和缓存。sample_key/native_id 由调用方提供，工具不生成评测题目清单 |
| 查询与采集选择 | layer/api/occurrence 只筛选已落盘结果；msProbe 采集范围沿用原配置；可选缓存观察支持一个 decode 或全程全层采集；单卡 Eager 可显式记录跨请求前缀复用 |
| 预测与张量 | 开启数值采集时，greedy 请求保留产生输出所用的 logits 和选词分数，多卡固定 seed 采样可在输出 rank 查到抽样前概率。只为已识别布局提供 Token 切片，其余保留整张量。prompt 每个位置的全词表和每个中间选词步骤超出采集范围。 |
| 执行路径 | 同步单机 ACLGraph 已在 Llama 整图和 Qwen 分段图的 TP1、TP2 上验收文本请求，详见下文逐响应图回执。单机多卡 V1 同步 Eager 支持单图、SSE 和带 seed 的全词表随机采样。单卡文本 Eager 批次支持同步或显式异步调度。多卡异步批次、跨机图模式、beam、推测解码、音视频和多图仍待适配。 |
| 数据范围 | 实际模块及注册 API 的前向输入输出；可选缓存观察单独提供已适配层的算子边界、地址计划和状态快照。设备 kernel 内部未观测 |
| 存储与恢复 | 当前配置同步保存真实张量；缓存原始字节受单前向预算和全程模式的请求预算限制，msProbe 仍按原配置保存；压缩去重、自动租约恢复和跨机传输未接入。离线查询依赖回执原路径，不是可自动搬迁的数据包 |

这些是本工具的实现边界，不代表 msProbe 上游所有能力的边界。更换模型或版本须重新核对源码、挂点和覆盖；GPU 基线解析、评测编排、数值比较与自动诊断由其他功能负责。

## 验收边界

独立离线测试覆盖公开 CLI、部署摘要交接、本机 HTTP 请求、会话租约、逐 Token 封存和离线反查，并以显式替身代替 Linux 设备观察及 worker 推理。测试使用两层合成模型、完整合成词表和合成张量字节，不是模型实测。

2026-11-17 已完成 Qwen3.5-27B、BF16、单 rank 同步 Eager 的真实 NPU 采集闭环验收，目标版本为 vLLM 0.20.2+empty、vLLM-Ascend 0.20.2rc1、msProbe 26.0.0；核对了采集开关输出一致性，并重新打开第二个输出 Token 对应前向的全部已索引非空输入输出张量。该结论仅对应固定环境和文本请求，不证明其他模型/版本或执行模式通过，也不表示延迟、吞吐和内存开销已达标。其他目标镜像仍须核对源码、挂点、进程身份和实际张量覆盖；性能开销另行测量。

2026-11-25 的单卡同步 Eager 验收另覆盖 DeepSeek-V2-Lite-Chat 的 27 个 MLA 层，并用 Llama 和 Qwen 复验普通注意力与 GDN。DeepSeek 整段和分块请求使用联调版 worker，最终读取器复核两组原件。最终版的分量预算逻辑另经真实 MLA 算子验证。[MLA 查询字段](#单卡同步-eager-的-mla-缓存)

## 启动隔离与目标源码核验

适配器 bootstrap 在主进程及 spawn 重放时移除自身脚本目录的顶层搜索入口，只保留包根；内部的 `adapters.coverage` 不应被第三方 `import coverage` 误认。不需要调用方设置 `PYTHONSAFEPATH` 或额外挂载注册源码来规避同名依赖。

begin 在第一次身份观察写日志之前创建独立尝试目录。arm、seal 和 status 的身份观察也各自使用新的目录，允许调用方使用尚不存在的 work-root/run-id；失败的观察日志保留，不创建成功租约或覆盖旧尝试。--plan 保持零写入。

新部署的准备回执写入 `capture_protocol=2`。启动时适配器在已加载的 vLLM 和 vLLM-Ascend 模块中定位请求分配、调度、worker 和前端方法。它按实际签名读取观察字段，并将位置参数和关键字参数原样传给引擎。请求参数改名时，须能从实参中唯一识别带有所需身份字段的对象。Eager 前向读取 `input_ids` 和 `positions`，图模式还需要 `num_tokens_padded`。

挂点回执记录实现类、方法名、定义该类的模块及文件 SHA256。实现来自框架命名空间之外时，回执还记录框架从哪个模块导出该类。换镜像后重新探测实际接口。`begin` 把本次部署的 `observed_hooks` 写入会话，后续需要在线观察的操作复核这份记录。打开历史部署时，准备回执标为协议 1 或缺少协议字段，才按旧源码摘要清单核验。

单请求的调度结果携带 `forward_id`、内部请求 ID 和输出序号。引擎消费该调度结果时，适配器核对请求实际输出的长度和末尾 Token，再登记接受事件。封存预测时，`seal` 核对前向已完成、生产向量的 rank 与采样行、文件摘要，以及引擎和 HTTP 返回的输出。例如连续两步都接受 Token 7，两条记录仍有各自的 `forward_id`。交换两步的向量会导致封存失败。

Eager 模块观察检查实际装饰器的直接 forward 分支及模型上已有的 hook。worker 的 `module_hook_error` 给出模块观察受限的原因，`token_prediction` 和 `batch_identity` 分别报告自己的能力。版本兼容性由每个模式的实际回执确认。

## 双卡图文、流式与固定 seed 采样

下表以双卡为例。单机多卡同步 Eager 的 Model Runner V1 按实际 TP 组封存证据，使用单请求和冷前缀。HTTP 请求带 `return_token_ids=true`，流式请求保存客户端实际收到的 SSE 字节。关闭缓存观测时也保留 msProbe 及引擎接受序列。图像用例在服务启动时启用视觉塔，采用单图和视觉权重并行，关闭跨请求前缀和多模态处理器缓存。

2026-11-24 的双卡 NPU 实测封存了 5 次正式请求。Llama 文本流式 greedy 和固定 seed 采样各做了缓存观测开关对照。Qwen 单张红图仅完成关闭缓存观测的请求。红图开启缓存观测时的 K/V、GDN 原值、蓝图正式对照、图文与流式随机采样的组合，以及四卡、八卡的这些生成场景，仍待实机验证。

| 查询字段（另需 source、request_id） | 返回内容 |
| --- | --- |
| `view=timeline` | 前向、各 rank 的本地证据、图片及 SSE 交付记录 |
| `event_index=2` | 客户端第 3 个 SSE 事件，零至多个输出序号和对应前向。用量事件可没有 Token |
| `output_index=1,rank=0` | 原始 logits、筛选后分数。固定 seed 分支还提供抽样前概率、有效 seed、温度、top-k/p、概率最高项和实际候选 |
| `output_index=1,rank=1,layer_index=3,cache_snapshot=key.after` | 产生第二个输出时，本卡文本注意力的计划和写后值。GDN 层沿用 conv/ssm 的前后快照 |
| `output_index=1,image_index=0,rank=1,stack=vision,layer_index=0,image_snapshot=visual.blocks.0.output` | 第二个输出的 text_forward_id 和实际执行视觉编码的 forward_id，附本卡第一视觉层的原生文件索引和输出值 |
| `prompt_position=P,rank=0,image_index=0,image_snapshot=fusion.result` | 读取覆盖 P 的前向在融合位置写入的嵌入。可用的 P 见图像的 feature、fusion_forward_ids 和对应 rank 行 |

SSE 保留重复 Token、空内容和独立用量事件。完成需要终止原因和 [DONE]。随机采样复用服务的实际抽样，要求显式 seed、正温度和 Ascend 全词表同步分支（关闭 enable_reduce_sample、enable_async_exponential）。封存核对概率与分数、候选概率及引擎接受 ID。

图片索引绑定 HTTP 原始字节及摘要、处理器标识和图像占位位置。视觉快照包括 pixels、grid、embedding、fusion.source、fusion.result，以及视觉块、patch_embed 和 merger 的 input/output。每卡保留实际多轴位置与一维 prompt 绝对位置。启用 full_request 时，图文快照共享本卡的单前向和请求预算，msProbe 单独计量。

## 单卡 ACLGraph 文本请求

`worker_capture.adapter="msprobe_pytorch_aclgraph"` 适用于已核对源码的 Ascend Model Runner V1。本节的单卡 BF16 采集配方使用同步调度、关闭前缀缓存、单请求，以及编译配置中的 `cudagraph_mode="FULL"` 或 `"PIECEWISE"`。目标解释器的准备回执记录 msProbe 版本与源码摘要。探测失败的部署在采集状态中给出原因。模型实测以对应请求的回执为准。

| 服务配置 | arm 设置 | 回执内容 |
|---|---|---|
| `native_dump=false` | 常规 arm | 调度、有效输入、接受结果、实际图重放 |
| `native_dump=true`（默认） | 常规 arm | 增加各前向的 msProbe 原生 Tensor 文件、层归属和完整词表 |
| `native_dump=true` 并声明 `decode_cache` | 加入 `cache_capture={"mode":"full_request","max_request_snapshot_bytes":...}` | 增加文本层输入输出、普通注意力 K/V 或 GDN 状态，以及每份快照的来源 |

部署时确定采集点。做三组生成对照时，为每种配置准备独立的图实例、编译缓存和采集输出目录。`decode_cache.max_snapshot_bytes` 约束单前向导出的原始快照，`max_device_snapshot_bytes` 约束观察器的设备快照分配，缺省取前者。请求预算跨前向累计。msProbe 原生文件单独计量。

`capture-read` 使用 `view="timeline"` 查看无输出的 prefill 块、产生首个输出的最后一块、以及每次 decode。按 `output_index`、`forward_id` 或 `prompt_position` 选择前向。`replays` 列出该前向的图实例、wrapper、批次描述符和重放序号。`layer_index` 选择文本层，`native_files` 列出可检查的原生 Tensor 文件。Qwen 的第二个输出使用 `output_index=1`，第 3 层可查 `key.input`、`value.input`、`key.after`、`value.after`，第 0 层可查 `conv.before`、`conv.after`、`ssm.before`、`ssm.after`。读取层记录中的 `plan` 可查有效槽位或状态行，`sources` 标明图内重放或图外调用。推理结果见 `inference_status`，单前向重放见 `graph_status`，联合证据缺项见 `cache_errors`。

msProbe 原生文件按实际 step、rank、调用名、调用序号与输入输出标识归档。例如 `Module.model.layers.3.…` 可直接归到第 3 层，独立的 `Aten.…` 调用保留在前向级文件索引中。模块融合后的内部层次只在原生记录提供对应名称时归属到层。`api` 与 `occurrence` 可选择该步的具体原生调用。mindie-debugger 的层边界快照保存有效 Token 上的 hidden states。

## 按实际 HTTP 响应查询图重放

在已准备 `msprobe_pytorch_aclgraph` 的单机纯 TP 文本服务上，单卡和多 rank 均支持 FULL 或 PIECEWISE。服务使用同步调度、冷前缀和 `--max-num-seqs 1`。非量化部署指定 BF16。已声明量化的模型按[量化部署验收](../../../references/quantized-deployment.md)显式指定计算 dtype，并将量化层调用关联到该请求的图重放。用于质量评测和 Token 预测时可设置 `worker_capture.native_dump=false`。普通文本、聊天与完整 SSE 的单输出请求在图轨迹中记录前端、调度、各 rank 的图对象身份和重放序号。编图过程记录完整子图序列，PIECEWISE 在每次请求中核对此序列。

保存原始完成、聊天响应或完整 SSE 事件中的 `id` 后，使用部署回执查询该请求。此操作不需要会话租约。流式请求须按顺序收齐相同响应 ID 的事件和 `[DONE]`，引擎逐次返回的 DELTA Token 在该请求内累加。

```json
{"operation":"graph-trace","source":{"path":"/work/deploy/verification-manifest.json","sha256":"<部署回执摘要>"},"response_id":"<实际 HTTP 响应 ID>"}
```

查询的 `source` 可以引用原始 verify 报告，或引用对该部署已完成且通过的语义 review 报告。使用 review 时，查询核对原始 verify、复核判断以及响应字节的摘要，再用原始交接检查在线 worker。轨迹的 `deployment` 字段保留调用方提供的引用。

通过 `scripts/verify.py --action capture-session --request … --work-root … --run-id …` 执行。输出 `graph_trace={path,sha256}`，其配套的 `graph_observation` 绑定相同响应、模式、部署和完整轨迹的 SHA256；质量评测可流式复核大型轨迹。完整轨迹记录实际请求 ID、逐 rank 同步调度身份和按位置排列的 `forwards`。无输出的分块 prefill 使用 `output_index=null`。实际产生 Token 的前向绑定调度器接受序号，每个 rank 均需具有本次模式及可回溯的图捕获记录。观察到回退或缺少 rank 时，查询返回非零并保留已有证据。

图模式下 `capture-session check/begin/arm/seal` 可选择 `profile="token_prediction"`。输出 rank 保存完整实际 logits 和 greedy 选词前分数在 CPU 以 FP64 softmax 归一化的全词表向量，并将输出、终止原因和各 rank 图回放绑定到同一次请求。`token-sample.json` 和采集回执的 `graph_trace` 字段可复核本次实际执行。全层 KV、GDN 状态快照仍按单卡图采集契约检查。

需要在同一组图中检查模块或算子时，部署前设置 `worker_capture.graph_diagnostic=true`。可选的 `graph_diagnostic_bytes` 是每个 worker 用于保存图诊断观察值的字节预算，须为正整数，默认 536870912。用完预算的观察点在回执中列为未覆盖。定点请求按真实图实例、目标 forward 和模块选择采集；额外部署的服务有独立的图实例身份。
