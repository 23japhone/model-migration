# 客户 GPU 单机采集

在已有 CUDA、PyTorch、vLLM 和同一模型文件的 GPU 主机上执行。代码按 vLLM V1 的 v0.20.2 GPUModelRunner 接口实现。客户 Token 阶段从 GPU 取回预测包。客户第三层按[诊断契约](../../../../vllm-precision-align/references/tensor.md#客户任务与独立入口)使用 NPU 与 CPU。GPU 定点张量采集在引擎启动前按冻结版本补装缺失的 msProbe，预测采集能读取其版本时附带已识别模块清单。采集对象为非流式、单返回的文本贪心请求，支持 TP=1 或单机纯 TP。逐题预测默认同步。受控预测可选同步或异步混批，独立定点张量采集使用同步 Eager 单请求。用 GPU 主机实际可见的 `nvidia-smi` 物理编号按 rank 顺序传入。worker 会读取本卡的 CUDA UUID 与所选设备逐一核对。

## 第二遍 GPU 预测

把完整的 `vllm-model-migration` Skill 和精度阶段回执中的 `gpu_request` 文件复制到 GPU 主机。原始请求中包含首轮报告摘要、原模型文件摘要、选中的题号、已应用原 Chat 模板的输入 Token ID，以及该题实际生成参数。使用与原 GPU 评测一致的模型、dtype 和量化。下列变量由本次任务给定。单卡时 `GPU_IDS` 只含一个编号，多卡时使用逗号分隔，例如 `4,7`。

```bash
GPU_CLI="$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts/gpu_collect.py"

"$GPU_PYTHON" "$GPU_CLI" --request "$GPU_REQUEST" --model "$MODEL_DIR" \
  --devices "$GPU_IDS" --engine-config "$GPU_ENGINE_JSON" --output "$NEW_TOKEN_DIR"
```

`--engine-config` 可省略。使用它传入原 GPU 部署中的 `dtype`、`quantization`、`max_model_len`、`gpu_memory_utilization`、`seed` 等 vLLM 构造参数，按实际设置选填。分块 prefill 可用 `enable_chunked_prefill` 与 `max_num_batched_tokens`。使用 `load_format` 时仅接受内置 DefaultModelLoader 的 `auto`、`pt`、`safetensors`。各 rank 的实际 dtype、量化、seed、权重加载方式和核心版本写入 `gpu_engine`，供三遍重放复核。入口默认使用 Eager，设置同步调度、单请求和本机多进程执行器。它创建的引擎在此次命令退出前关闭。排查改版 vLLM 时可查看[上游多进程执行器](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/v1/executor/multiproc_executor.py)和[调度器](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/v1/core/sched/scheduler.py)。

每个 rank 在同一次调度中收到相同的前向标识，并核验真实前文及输出行。只在输出 rank 保存完整有效词表的原始 logits、贪心选词前最后一份规则处理分数的 FP64 softmax 及候选 ID。封存时逐步核对 EngineCore 实际接受 ID、最终返回 ID 和该步每个 rank 的原始记录。分块 prefill 中未出词的块不生成预测样本。第二遍独立命令没有数据集评分器，同轮评分的 review 会记录为 unavailable，预测向量仍可比较。

对 [W8A8 Dense 诊断](../../../../vllm-precision-align/references/tensor.md#w8a8-dense-的数值诊断)，使用同一文件清单，`--engine-config` 提供原部署实际生效的 `dtype=bfloat16` 与 `quantization=compressed-tensors`。`gpu_engine.w8a8` 保存加载后实际存在的 INT8 Linear scheme、静态或动态模式及模块路径。多卡原件增加按 GPU rank 排列的 `rank_layers`，配方和实际引擎配置须在各 GPU rank 一致。第三层复核这份记录和全部 GPU rank 的实际出词前向，NPU/CPU 数值诊断可使用不同的 NPU TP 大小。

W8A8 NPU TP1、TP2、TP4、TP8 图诊断允许 GPU 使用 Eager 或已核验的 CUDA Graph。GPU 预测保留自身的实际模式和前向原件，NPU 目标步按其启动配置逐 rank 核对 `FULL` 或 `PIECEWISE`。两端以同一 checkpoint 和量化配方进行对照。

整体复制 `$NEW_TOKEN_DIR`，保留子目录名字和文件字节。将 `token-bundle.json` 在接收端的绝对路径及其 SHA256 交给客户流程的 `context.evidence`。包内预测记录、评分状态、冻结请求、可用的 `tensor-inventory.json` 和二进制向量使用相对路径。逐题失败信息见 `collection-errors.json`。已有成功题仍生成预测包，命令以非零退出码提示缺项。

### GPU 调试依赖

使用 `tensor-plan-v1` 时，主进程先在调用 `gpu_collect.py` 的 Python 中按 `runtime_versions.gpu.msprobe` 准备 msProbe。各 TP rank 启动后复核实际版本。在原命令附加 `--debug-wheelhouse /data/debug-wheels` 可完全离线安装；目录和摘要格式见[调试依赖契约](contract.md#调试依赖自动准备)。先查看输出目录的 `debug-tool-preparation.json`：缺包安装成功为 `installed`，已就绪为 `reused`。准备失败时返回非零退出码，原因写入回执，引擎尚未加载。再次执行请指定新的输出目录，沿用同一 Python 即可验证复用。仅运行 Token 预测时，msProbe 仍为可选。

要取得与其他请求共享前向的 GPU 参考，在 `--engine-config` 内设置 `continuous_batching`，提供至少两个目标或一个目标及冻结的同伴。报告以各 rank 实际布局判定 `mixed` 或 `single_request`。[配置及采集命令](../../../../../references/continuous-batching.md#gpu-参考)

## 第二遍 CUDA Graph 预测

使用已核验的 vLLM 0.20.2。在原 GPU 的 `--engine-config` JSON 中指定原部署的 `compilation_config.cudagraph_mode` 为 `FULL` 或 `PIECEWISE`。可附带原部署的 `cudagraph_capture_sizes`。所选范围应覆盖冻结题目的每个实际输入批次。可在同级设置原 GPU 配置的 `attention_backend`。A100 的 FlashAttention-2 在 vLLM 中仅支持统一批次整图，运行时可能将 FULL 降为 FULL_AND_PIECEWISE，采集会记录该题失败。vLLM 的 TRITON_ATTN 支持混合批次整图。下例覆盖九个 prompt Token 和逐 Token 解码。

```json
{"compilation_config":{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,9]}}
```

`token-record.json` 的 `graph_mode` 和 `graph_forwards` 覆盖包括分块 prefill 在内的全部物理前向。每个前向引用每个 rank 的原件，记录实际输入行、位置、输出序号、物理设备和 `graph_execution`。其中 `descriptor` 保存 vLLM 当次调度选中的原始批描述符。已生效的图模式、捕获尺寸和注意力后端保存在 `gpu_engine`。只有实际的 PyTorch CUDA 图对象调用 `replay()` 返回后才写入 `replays`。每项包含进程内图对象身份、零起始回放序号、编译图段编号和总段数。FULL 每个前向核验一次整图回放，PIECEWISE 逐个核验完整编译顺序。缺少图轨迹或非输出 rank 记录时，已绑定且完整的双端预测仍参与 Token 比较，报告逐题列出采集缺口。已提供的前向、物理设备、输入行和接受事件必须与该题匹配。全词表向量和实际接受 Token 的位置索引继续使用 `native_forwards`。图模式不采集 Eager 的模块调用清单。[vLLM 0.20.2 CUDA 图包装器](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/compilation/cuda_graph.py)

在 A100 80 GB、vLLM 0.20.2、Qwen3-14B BF16 上，九个固定输入 Token 生成三个 Token 的四种组合已经完成 GPU 包采集与导入。FULL 使用 TRITON_ATTN，TP=1 和 TP=2 的各 rank 均实测每个前向一次整图 replay。PIECEWISE 使用 FLASH_ATTN，两个拓扑的各 rank 均实测每次前向 41 段 replay。四次实测均取得 151936 维原始 logits 和处理后概率，实际接受序列为 `[11,220,16]`。该验收使用独立冻结请求。分块 prefill 另以两层随机权重 Llama 在真实 A100 上核验：九个输入分为 4、4、1，前两块只写图前向，两次解码后共封存五次物理前向、三个输出。

2026-12-04 的独立短输入验收还使用了真实 Llama-3-8B-Instruct 和 Qwen3.5-27B 权重。两端分别运行相同的九个输入 ID，以原生样本 ID `cross-sample` 调用公开 Token 比较器。两端三个位置的接受 ID 与停止原因均相同。下列四组在首个位置的全词表数值超过工程初值（logits 0.05、处理后概率 0.001）。

| 模型与图模式 | TP | 每个 rank 每个前向的实测 replay 数（GPU / NPU） | 有效词表 | 首步 logits / 概率最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| Llama-3-8B-Instruct FULL | 1 | 1 / 1 | 128256 | 0.1875 / 0.013766 |
| Llama-3-8B-Instruct FULL | 2 | 1 / 1 | 128256 | 0.15625 / 0.001671 |
| Qwen3.5-27B PIECEWISE | 1 | 65 / 65 | 248320 | 0.15625 / 0.009624 |
| Qwen3.5-27B PIECEWISE | 2 | 65 / 65 | 248320 | 0.15625 / 0.012954 |

数值属于上述具体运行。Llama 的两种拓扑分别在同一 GPU 引擎内重复发送相同输入，三步 logits 与概率均逐字节相同。独立重启的 GPU 引擎间观察到分数变化，具体内核原因尚未定位。这组请求的样本来自固定短输入，客户首轮质量触发及第三层诊断另按各自回执核验。

## 第三遍定点张量

第三遍 GPU 定点张量使用同步 Eager。独立 GPU/NPU 比较从同一题的第二遍首个可比较异常和双端共同范围生成 `tensor-plan.json`。把计划原件复制到 GPU 主机，保留第二遍 GPU 请求用于复核题号、首轮质量、模型、已渲染输入和同题的生效参数。两台主机可以分次运行。

```bash
"$GPU_PYTHON" "$GPU_CLI" --request "$TENSOR_PLAN" --model "$MODEL_DIR" \
  --model-files "$GPU_REQUEST" --devices "$GPU_IDS" \
  --engine-config "$GPU_ENGINE_JSON" --output "$NEW_TENSOR_DIR"
```

`--model-files` 还接受首轮的相对文件名到 SHA256 的 JSON 对象，此路径要求计划本身已给出目标题生效的完整采样配置。每个 worker 重新核对实际模型文件、TP 设备及软件版本。msProbe 仅在实际生成前文匹配时采集清单内的目标调用和槽位。单卡交付 `rank-0/tensor-bundle.json`。TP 多卡交付 `tensor-package.json`，其中包括完整 rank 索引、实际接受回执和唯一输出 rank 的预测。复制整个输出目录并提交入口文件的新绝对路径及 SHA256；各 rank 的原生索引、目标前向、张量和向量引用都相对于所属入口解析。

自动清单仅覆盖实测可识别的标准稠密线性层与已知 RMSNorm 边界。它使用各 rank 的真实模块类型、分组属性、输入输出形状和权重分区记录线性层输入、权重、偏置及输出。QKV 记录 Q/K/V 的全局头编号及可重复的 KV 头。行并行的归约前局部和与归约后复制结果分别记录。第三遍在实际调用上再次核对已识别模块的分片轴、区间、head 编号或归约状态。等宽分片的逻辑身份发生变化时，该槽位记录缺口。其余调用或缺少证据的分区列在 `uncovered`，可交付复核过的双端 scope。可见范围、CPU 参考适用算子和逐槽位结论以比较回执为准。

输出目录必须是模型、技能目录外的新目录。缺文件、模型身份改变、采样参数未知、版本或拓扑不符及目标前文未复现均保留原因。单机纯 TP 的运行时结论按模型、图模式、拓扑和当次回执分别核验。

## 第一遍 GPU 原生 HTTP 评分与 CUDA 图回执

受控多题评分在 `--sample` 中列出各题并设置 `continuous_batching`。同一轮原生 EvalScope 评分后按 `subset` 和原生 `index` 逐题封存。[多题 GPU 评分与验收](../../../../../references/continuous-batching.md#gpu-参考)

以下示例在专用 vLLM 0.20.2 图服务上用 EvalScope 1.14.1 评一个文本样本。原评分请求经标准 `/v1/chat/completions` 到达服务，采集器记录 HTTP 请求与响应、调度器内外请求 ID、实际 prompt ID、生成 Token 及所有 TP rank 的 replay。输入包含原生模型文件摘要及单个 `cases` 项，填写 `subset`、稳定 `sample_id`、实际 chat 模板渲染的 `prompt_token_ids` 和 `generation_config`。可复用显式冻结的单题原件。首次主动评分也可直接提供这份结构，无需预填质量报告摘要。

```bash
VERIFY_SCRIPTS="$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts"
export PYTHONPATH="$VERIFY_SCRIPTS:$MIGRATION_SKILL_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
"$GPU_PYTHON" "$VERIFY_SCRIPTS/gpu_http_quality.py" prepare --sample "$ONE_SAMPLE" \
  --mode "$GRAPH_MODE" --devices "$GPU_IDS" --output "$NEW_HTTP_DIR"
```

`prepare` 输出 `observed-server.json`。把其 `environment` 与 `arguments` 加入本次专用服务的启动配置，保留原模型、dtype、attention 后端与图编译配置；配置 `--no-async-scheduling --no-enable-prefix-caching --max-num-seqs 1`，TP 数须等于设备数。将服务绑定到本机或其他现有的受控访问端点，启动后只向本次会话发送该题的一次评分请求。原生 EvalScope 的 `model` 须为实际 served model name，使用 `limit=1`、单次重复、非流式、贪心生成，保留其原始 reports、reviews 和 predictions。指标与 EvalScope 文件中的原名相同。一次会话对应一个样本。

```bash
"$GPU_PYTHON" "$VERIFY_SCRIPTS/gpu_http_quality.py" seal --sample "$ONE_SAMPLE" \
  --capture "$NEW_HTTP_DIR" --evalscope "$EVALSCOPE_WORK_DIR" \
  --dataset gsm8k --subset main --metric accuracy --index 0
```

`quality-graph.json` 记录实际分数、两层请求 ID、输出、运行时引擎、每个物理前向的 rank 原件及其 SHA256，`trace_root` 指向原件目录。准备时如 GPU 发布包仅含原样本模型文件的子集，可用 `--runtime-model-files` 明确提供其实际文件名至 SHA256 的 JSON 映射。允许省略根目录 README、已核对字节摘要且只声明 framework/task 的两份 ModelScope configuration.json，以及保留索引与全部实际 safetensors 时的 original/consolidated.NN.pth 备用权重。config.json、tokenizer、索引、建模代码及其他声明文件均须有相同摘要。worker 检查实际权重文件集合和内容，回执列出两份清单身份及省略项。两份完整清单一致性以回执的实际身份为准。若 vLLM 将某个物理前向回退到其他模式，该次 HTTP 继续评分，原生评审保留分数，图回执封存会指出缺失前向。评分输出保留原始问题和回答，归档时与普通评分原件使用相同访问范围。
