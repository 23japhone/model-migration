# 客户 GPU 单机采集

在已有 CUDA、PyTorch、vLLM 和同一模型文件的 GPU 主机上执行。代码按 vLLM V1 的 v0.20.2 同步 GPUModelRunner 接口实现。客户 Token 阶段从 GPU 取回预测包。客户第三层按[诊断契约](../../../../vllm-precision-align/references/tensor.md#客户任务与独立入口)使用 NPU 与 CPU。独立 GPU/NPU 张量比较需要在 GPU 实装 msProbe，预测采集能读取其版本时附带已识别模块清单。支持单文本请求、单返回、非流式、贪心、Eager、TP=1 或单机纯 TP。用 GPU 主机实际可见的 `nvidia-smi` 物理编号按 rank 顺序传入。worker 会读取本卡的 CUDA UUID 与所选设备逐一核对。

## 第二遍 GPU 预测

把完整的 `vllm-model-migration` Skill 和精度阶段回执中的 `gpu_request` 文件复制到 GPU 主机。原始请求中包含首轮报告摘要、原模型文件摘要、退化题号、已应用原 Chat 模板的输入 Token ID，以及该题实际生成参数。使用与原 GPU 评测一致的模型、dtype 和量化。下列变量由本次任务给定。单卡时 `GPU_IDS` 只含一个编号，多卡时使用逗号分隔，例如 `4,7`。

```bash
GPU_CLI="$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts/gpu_collect.py"

"$GPU_PYTHON" "$GPU_CLI" --request "$GPU_REQUEST" --model "$MODEL_DIR" \
  --devices "$GPU_IDS" --engine-config "$GPU_ENGINE_JSON" --output "$NEW_TOKEN_DIR"
```

`--engine-config` 可省略。使用它传入原 GPU 部署中的 `dtype`、`quantization`、`max_model_len`、`gpu_memory_utilization`、`seed` 等 vLLM 构造参数，按实际设置选填。分块 prefill 可用 `enable_chunked_prefill` 与 `max_num_batched_tokens`。使用 `load_format` 时仅接受内置 DefaultModelLoader 的 `auto`、`pt`、`safetensors`。各 rank 的实际 dtype、量化、seed、权重加载方式和核心版本写入 `gpu_engine`，供三遍重放复核。入口自动设置 Eager、同步调度、单请求以及本机多进程执行器。它创建的引擎在此次命令退出前关闭。排查改版 vLLM 时可查看[上游多进程执行器](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/v1/executor/multiproc_executor.py)和[调度器](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/v1/core/sched/scheduler.py)。

每个 rank 在同一次调度中收到相同的前向标识，并核验真实前文及输出行。只在输出 rank 保存完整有效词表的原始 logits、贪心选词前最后一份规则处理分数的 FP64 softmax 及候选 ID。封存时逐步核对 EngineCore 实际接受 ID、最终返回 ID 和该步每个 rank 的原始记录。分块 prefill 中未出词的块不生成预测样本。第二遍独立命令没有数据集评分器，同轮评分的 review 会记录为 unavailable，预测向量仍可比较。

整体复制 `$NEW_TOKEN_DIR`，保留子目录名字和文件字节。将 `token-bundle.json` 在接收端的绝对路径及其 SHA256 交给客户流程的 `context.evidence`。包内预测记录、评分状态、冻结请求、可用的 `tensor-inventory.json` 和二进制向量使用相对路径。逐题失败信息见 `collection-errors.json`。已有成功题仍生成预测包，命令以非零退出码提示缺项。

## 第三遍定点张量

独立 GPU/NPU 比较从同一题的第二遍首个可比较异常和双端共同范围生成 `tensor-plan.json`。把计划原件复制到 GPU 主机，保留第二遍 GPU 请求用于复核题号、首轮质量、模型、已渲染输入和同题的生效参数。两台主机可以分次运行。

```bash
"$GPU_PYTHON" "$GPU_CLI" --request "$TENSOR_PLAN" --model "$MODEL_DIR" \
  --model-files "$GPU_REQUEST" --devices "$GPU_IDS" \
  --engine-config "$GPU_ENGINE_JSON" --output "$NEW_TENSOR_DIR"
```

`--model-files` 还接受首轮的相对文件名到 SHA256 的 JSON 对象，此路径要求计划本身已给出目标题生效的完整采样配置。每个 worker 重新核对实际模型文件、TP 设备及软件版本。msProbe 仅在实际生成前文匹配时采集清单内的目标调用和槽位。单卡交付 `rank-0/tensor-bundle.json`。TP 多卡交付 `tensor-package.json`，其中包括完整 rank 索引、实际接受回执和唯一输出 rank 的预测。复制整个输出目录并提交入口文件的新绝对路径及 SHA256；各 rank 的原生索引、目标前向、张量和向量引用都相对于所属入口解析。

自动清单仅覆盖实测可识别的标准稠密线性层与已知 RMSNorm 边界。它使用各 rank 的真实模块类型、分组属性、输入输出形状和权重分区记录线性层输入、权重、偏置及输出。QKV 记录 Q/K/V 的全局头编号及可重复的 KV 头。行并行的归约前局部和与归约后复制结果分别记录。第三遍在实际调用上再次核对已识别模块的分片轴、区间、head 编号或归约状态。等宽分片的逻辑身份发生变化时，该槽位记录缺口。其余调用或缺少证据的分区列在 `uncovered`，可交付复核过的双端 scope。可见范围、CPU 参考适用算子和逐槽位结论以比较回执为准。

输出目录必须是模型、技能目录外的新目录。缺文件、模型身份改变、采样参数未知、版本或拓扑不符及目标前文未复现均保留原因。源代码接口和 CPU 多进程回归已经核对，真实 CUDA 与 GPU/NPU 联合结果须以实际机器采集为准。
