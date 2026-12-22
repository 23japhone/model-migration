# 从首个异常 Token 对齐张量与算子

精度阶段的入口为 `scripts/precision.py --action tensor`。客户任务在这里签发并执行单题 NPU/CPU 诊断请求。独立模式可对已采集的 GPU/NPU 张量做数值比较。

启用 `accuracy.continuous_batching` 后，每次诊断仍定位一道题，但会同时提交与它共享前向的原始同伴请求。首差前的成员、顺序和有效行都匹配后，才将模块或 API 的结果归到该现场。`batch_scope=physical_forward` 表示比较整批，`member` 表示已定位到目标成员。[连续批处理的证据与实机验收](../../../references/continuous-batching.md)

## 客户任务与独立入口

客户入口在第二遍确认同题、同前文的双端首差后提交 `handoff="npu_cpu"`。逐题回执中的 `diagnostic_request` 指向 `npu-cpu-diagnostic-request-v1`。请求冻结原题、模型身份、目标位置和前文、NPU 重放证据、数据类型容差及 `accuracy.tensor_alignment` 的显式覆盖。

1. 重放同题、同前文的目标步。复用固定的部署、原始输入和实际 TP 成员。取得预测后核对第二层记录，复现失败时保留 `not_reproduced` 和本次回执。
2. Eager 部署的 worker 使用 msProbe 的 `tensor/mix` 配置。L0 窗口仅保存模块回调的实参、状态与输出，L1 窗口仅保存选定异常模块调用下的原生 API dump。宿主机通过 Docker 调度复算。比较器在本次采集使用的容器内启动独立 Python 进程，沿用服务解释器和运行环境，在 CPU 上加载张量。宿主机只需可用的 Python 和 Docker CLI。在 CPU 上使用采集时的实参、参数、缓冲区和模块属性执行参考前向，按输出槽位和数据类型计算误差。部分模块没有可核实的 CPU 路径时，在 `module_report.uncovered` 记录原因。单机纯 TP 按 rank 归属比较，涉及通信的参考需要完整成员和已验证的切分语义。
3. Eager 路径上，每个已确认超限的模块调用单独进入 L1，范围由模块路径、调用序号、rank 和输入摘要确定。用捕获的实际操作数执行 msProbe 原生 `acc_check`，读取前向输出的原生判据。L1 复测使用当前 NPU 与 CPU 的计算结果。L0 容差与 L1 原生阈值分别记录。[msProbe 单 API 精度检测说明](https://github.com/Ascend/msprobe/blob/master/docs/zh/user_guide/accuracy_checker/pytorch_accuracy_checker_instruct.md)
4. `tensor-report.json` 的逐题记录引用 L0 报告和 `l1[].api_report`。已确认的 API 数值超限见 `failed_apis`，已观察到、CPU 或 acc_check 缺乏对照能力的调用见 `uncovered_apis`。警告见 `warnings`，缺文件、采集无法归属、工具执行错误等缺口见 `uncovered`。L0 已超限且所有可测 API 均通过时保留模块差异，其余调用仍待定位。

Qwen3-14B 的模块级 CPU 重算适用于单卡 BF16、未量化的 Eager 文本路径。受控混批时，已适配模块按目标成员的 Token 区间或采样行取值，并按该请求的页表读取历史 K/V。首个输出 Token 使用预填充前向，后续 Token 使用带本层历史 K/V 的解码前向。阶段仍按冻结的容差报告每次真实调用。归档包可用于回查当时的调用。若采集描述只有 `unresolved`，需在启用相应采集能力的 worker 上取得父子调用、输出头权重及历史 K/V。[Qwen3 模块覆盖与实物要求](../skills/vllm-precision-compare/references/tensor.md#qwen3-14b-的模块级-cpu-重算)

### W8A8 Dense 的数值诊断

在关闭前缀缓存的自有 Docker 服务上，W8A8 Dense 支持单机纯 TP 的 Eager 诊断。`FULL` 和 `PIECEWISE` 图诊断接受 NPU TP1、TP2、TP4、TP8。启用受控混批后按目标成员的有效 Token 行读取激活及动态 scale，并核对参与通信的 rank。两端使用同一份 `compressed-tensors` INT8 checkpoint 和 BF16 计算 dtype。权重采用对称逐输出通道 scale，激活采用对称静态逐张量或动态逐 token scale。客户入口沿用 EvalScope 选题和 Token 首差。GPU 预测须有实际出词的 `native_forwards` 及 worker 记录的 `gpu_engine.w8a8`。GPU 端 TP 可独立选择，使用 Eager 或经核验的 CUDA Graph。独立的 GPU/NPU 逐 rank 张量对照继续要求同拓扑。配方不同或缺少证据时，保留已有质量与预测结果，第三层标记证据不足。

每个 Dense 调用的 `w8a8-linear-call-v1` 原件包含模块输入、实际量化 API 的整数码、GEMM 的 INT8 操作数、有效 scale、bias 和结果。静态记录实际输入 scale、逆乘数、零点及组合 `deq_scale`。动态记录量化 API 返回及 GEMM 消费的逐 token scale。行并行按各 rank 本地 K 分片复算动态 scale，跨 TP 数量时 K 分片的变化本身会影响量化误差。NZ 权重由 NPU 观察副本转成逻辑 ND 后归档。多卡原件还记录逻辑 K/N 分片、rank、bias 归属及实际通信的输入、输出和成员次序。

L0 分别比较 INT8 量化码、以实测编码为输入的本地 GEMM、实际通信与模块返回。标准行并行按 TP 组求和，标准列并行在启用 `gather_output` 时按 rank 沿最后一维拼接。普通 QKV 和 gate/up 打包投影保留本地分片，QKV 记录 GQA 的 KV 头复制。通信检查使用各 rank 的实测局部输出，报告另存将各 rank 的 CPU GEMM 串联得到的模块参考。整数码精确比较，浮点输出沿用冻结 dtype 阈值。

L1 按 rank 复采失败调用。通信超差时，从同一次 Eager 或图前向读取组内全部 rank 的实际通信操作数。每个 rank 的输入摘要均复核 L0。若缺少同伴，保留仍可验证的本地数值结论。CPU 参考在采集容器内执行，报告单列 msProbe 原生 `acc_check` 的状态。

目标机器为两种配方分别开新任务，保存模型 revision、权重摘要、镜像摘要、vLLM、vLLM-Ascend、torch_npu/CANN 和设备身份。参考实现基于 vLLM-Ascend v0.30.0 的 Dense INT8 算子实参。Eager 多卡实机首验的 NPU argv 使用 `--dtype bfloat16 --enforce-eager --no-async-scheduling --no-enable-prefix-caching --max-num-seqs 1 --tensor-parallel-size 2`。先通过[量化部署验收](../../vllm-migration-execute/references/quantized-deployment.md)，再从客户入口使用同配方、同评测条件的真实 GPU TP1 逐题基线运行 EvalScope。预量化资产候选需核对 TP2 下的实际投影和量化实现。[静态 TinyLlama](https://huggingface.co/nm-testing/TinyLlama-1.1B-Chat-v1.0-W8A8_channel_weight_static_per_tensor-e2e/blob/main/config.json) · [动态 Qwen3-4B](https://huggingface.co/RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8/blob/main/config.json)

出现已确认的质量退化后，按 [GPU 预测采集契约](../../vllm-migration-execute/skills/verify-agent/references/gpu-collection.md#第二遍-gpu-预测)运行 `gpu_collect.py`。复核实际配方、完整词表和前向索引，导回预测包并续接客户任务。两种配方分别覆盖 prefill 首个预测与 decode 后续预测，逐项核查以下证据。

| 阶段 | 实机验收证据 |
| --- | --- |
| 任务质量与 Token | 同评测协议下的逐题报告及首差位置，NPU 两个 rank 的同一次实际出词前向，GPU 按自身 TP 保留实际前向证据 |
| L0 模块 | 两个 rank 的 K/N 分片、整数码、权重和 scale，行并行局部贡献及 all-reduce 输出，各 rank 的 bias 归属，容器内 CPU `execution`。动态正例包含至少两个不同的有效行或 rank scale |
| L1 API | 局部计算超差命中对应 rank 和量化/GEMM 边界，通信超差时同一前向采齐两个 rank 并报告 `distributed_api`。同时记录 `observed_execution` 和原生 `acc_check` 结果。 |

质量未退化或预测无首差时记为未触发。L0 无数值超差时 L1 同样未触发。实机首验仍待执行。ModelSlim、MoE、TP4 及以上的量化图诊断、FP16 输出、多机和非标准 TP 通信路径另行评估。

#### W8A8 TP1 图模式验收

分别用 `environment.execution_mode=FULL` 和 `PIECEWISE` 启动单卡服务，核对实际 argv 中的 `--compilation-config`、`--tensor-parallel-size 1`、BF16、同步调度、单活动请求和冷前缀设置。两种配方各测 prefill 首个输出和 decode 后续输出，共八个场景。GPU 端记录实际预测模式和量化配方。NPU 端核验目标接受步的一次整图 replay 或有序分段 replay，以及量化算子对应的图段或分段间执行位置。

L0 和 L1 均保存实际量化与 GEMM 边界。动态 scale 随有效行裁剪，逐输出通道 scale 保留完整。跨段检查量化输出、GEMM 输入及动态 scale 的实际来源。可观察到静态或动态 AddRMSNorm+Quant 时，用融合算子的实测输入和输出验证该边界，报告标明 `fused_quantize`，并在 `unobserved_intermediates` 记录融合内部未观测的 RMSNorm 输出。L1 单列原生 `acc_check`，缺少可投影的 API 和参数时注明原因。验收时补测带 padding 的图桶、同桶连续 replay 及已知数值超差。图回退、缺少分段或不可观察的融合边界按其实际状态报告。正式评测无触发样本时，用显式冻结的样本复核第三层，并记录自动触发状态。 [上游融合算子来源](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/compilation/passes/norm_quant_fusion_pass.py)

#### W8A8 TP2 图模式验收

1. 在单机两张 NPU 上以现有客户入口发起任务，分别指定 `environment.execution_mode=FULL` 和 `PIECEWISE`。核对实际启动命令的 `--tensor-parallel-size 2`、BF16、同步调度、单活动请求和冷前缀。静态和动态配方分别存档镜像、量化配置与权重身份。GPU 使用同一 checkpoint 的 Eager 或实际请求重放已核验的 CUDA Graph。
2. 两种配方在两种模式下各核验 prefill 首个输出及 decode 后续输出，共 8 个场景。对同题评测和预测留档，核对两个 rank 在目标接受步的一次整图重放或各自有序图段。报告图回退、预算耗尽或缺少图段的具体位置。无自然质量退化时，另用冻结单题复核第三层。
3. 核对 L0 各 rank 的 INT8 码、GEMM 消费的 scale、本地 GEMM 输出和 TP 通信输入输出。行并行核实各 K 分片及 bias 只加一次。若使用启用了输出收集的普通列并行，按标准组顺序核对拼接。动态正例应包含不同的 rank scale。分段图补测量化、GEMM 或通信跨执行段，以及同桶重放和 padding。
4. 分别验收本地和通信超差。L1 本地用例只归因到异常 rank。通信超差用例只发起一次组内复采，在 `distributed_api` 中核对各 rank 的结果和实际重放位置。原图复算与独立 `acc_check` 单独核验。融合 GEMM 通信、reduce-scatter 与打包投影的输出收集按未适配边界报告。

已签发的单题诊断 JSON 可直接作为下方命令的 `REQUEST`。同一 run-id 重试或通过客户入口 `migrate.py --task … --resume …` 续跑时，L0 都重新执行目标 NPU 前向。调整浮点容差也会产生新的采集回执和模块报告。仅本轮超差的模块调用进入 L1。

#### 在目标机器验收 L0

保留已部署的服务容器、可复现首差的请求及 worker 的采集挂载。若图模式使用独立诊断部署，复算跟随实际产出本次 L0 的诊断容器。宿主机可使用未安装 PyTorch 的 Python。设置 `MIGRATION_SKILL_ROOT` 为完整总 Skill，`WORK_ROOT` 为包外可写目录，`REQUEST` 为已签发的单题诊断文件。给 `RUN_ID` 取一个运行标识（如 `l0-check`），两次执行使用相同的变量值。

```bash
python3 "$MIGRATION_SKILL_ROOT/skills/vllm-precision-align/scripts/precision.py" \
  --action tensor --request "$REQUEST" --work-root "$WORK_ROOT" --run-id "$RUN_ID"
```

从各自阶段清单的 `tensor_report.path` 找到逐题记录，打开 `module_report.path`。两轮报告应有不同的 `execution.attempt_id` 和 `execution.capture_receipt`。逐轮将 `execution.trace_id`、`execution.forward_id` 与该轮 `capture.path` 中的同名字段核对。将实际采集部署交接中的 `resource.identity.container_id` 赋给 `CONTAINER_ID`，执行下方命令，把输出对照 `execution.identity` 中的容器 ID、镜像 ID 和启动时间。确认 `execution.device` 为 `cpu`，并检查 `execution.python`、`execution.torch_version` 和 `coverage.compared_module_calls`。数值验收使用该报告的 `failed_modules`、`uncovered` 和每个输出槽位的容差。

```bash
docker inspect --format '{{.Id}} {{.Image}} {{.State.StartedAt}}' "$CONTAINER_ID"
```

服务无法重新采集时，逐题结果为 `awaiting_collection`。目标预测未复现时为 `not_reproduced`。采集已成功但容器身份、挂载或 Python 环境未通过核对时，逐题结果为 `insufficient_evidence`，附 `cpu_status=blocked`、采集回执和原因。已执行的 CPU 作业用 `cpu_status=completed` 标识，具体模块的数值超限与覆盖缺项分别记录。

### FULL 与 PIECEWISE 的目标步诊断

客户图部署在编译前启用 `worker_capture.graph_diagnostic=true`。单机纯 TP 的每个 rank 在模块边界登记设备复制，在目标前向完成后读取该次 replay 更新的值。`worker_capture.graph_diagnostic_bytes` 指定每个 worker 的设备快照预算。直接配置采集器时默认 512 MiB，客户入口默认每 rank 2 GiB，可通过 `environment.graph_diagnostic_bytes` 调整。各捕图尺寸均分预算，同一尺寸的分段共享一份，图外执行另预留一份。每个观察点注明所属图、跨子图边界或图外执行。预算耗尽和算子融合造成的缺口随数值结论一同报告。

| 诊断项 | 现场输入与 CPU 参考 |
| --- | --- |
| 线性与归一化 | 本 rank 的有效输入、实际权重、偏置和残差。行并行归约及列并行收集还需要完整的 TP 成员 |
| 普通因果注意力 | 有效 Q 和按当前请求页表读取的历史 K/V。另核对本轮物理槽位写入的 K 和 V |
| Qwen3.5 GDN | 根据实测输入、卷积权重和状态行重算卷积输出与状态，按衰减、更新门及前态重算递归输出和终态。分块 prefill 另核对实际缓存写回 |
| L1 | `modules[].apis[]` 记录可观察的图内或图外执行输出与 CPU 参考，`modules[].native` 单列独立 msProbe 复测及 CSV。观察到 `vllm.all_reduce` 时使用同一步 TP 全员的本地操作数求和。独立复测 ATen 调用时按实测 dispatcher 重载执行，绑定名记录在原生复测回执中。融合后端的结论使用可定位的执行边界 |

同一服务按 rank 核对目标步之前的调度和图实例。独立的诊断服务可由 Agent 上下文 `diagnostic_capture_deployment` 提供带 SHA256 的部署回执。重新捕图时核对模型、软件版本、编译和调度参数、TP、前文、目标 Token、全词表 logits 与处理后概率，以及有序子图的稳定编译指纹。轨迹或指纹不足、结构变化或数值不复现时保留原因。独立组件验收可在 `tensor_alignment` 计划里用 `component_probe.original_receipt` 绑定同部署真实 NPU Token 回执，用 `component_probe.token_comparison` 绑定同一步的正式 GPU/NPU 首差。`npu-graph-component-capture-v1` 单独交付设备实物；客户第三层流程仍按第一层选题和第二层首差签发正式诊断。

下文说明独立 GPU/NPU 数值比较。其请求包含 `schema_version="1.0"`、`quality_report`、`token_report` 和数组 `evidence`，支持可选的 `tensor_alignment`。报告及数组项使用 `{path,sha256}` 引用。需要本地 NPU 采集时再给首轮冻结的 `native_request`。以下命令中，`MIGRATION_SKILL_ROOT` 指向已安装的完整总 Skill。

```bash
python3 "$MIGRATION_SKILL_ROOT/skills/vllm-precision-align/scripts/precision.py" --action tensor --request "$REQUEST" --work-root "$WORK_ROOT" --run-id "$RUN_ID"
```

在首轮质量报告的诊断范围内，第二遍同题同前文的双端预测比较为 `mismatch` 时进入取证。目标是第 `p` 个输出的预测行，前文为 prompt 加前 `p-1` 个实际接受 ID。分块 prefill 只取包含最后一个有效 prompt 位置的前向。两端的物理 forward_id 可不同。相同选词下的 logits 或概率超限同样触发采集。单侧提前结束、仅停止原因不同和输入不一致在报告中单列。

## 冻结共同范围

在独立阶段请求的 `evidence` 中提交一个 `tensor-scope-v1` 双端映射，或分别提供两端的 `tensor-inventory-v1` 可观察调用清单。清单可从实际模型模块、已绑定的 API 名和已核验签名整理。每个模型用首轮协议的 `model_identity`。异构融合按已经核对的共同输入输出边界映射。重名调用各用独立逻辑 ID 与从零计数的层内 `occurrence`。没有可证明的映射时，阶段返回 `needs_scope`。

以下是一项模块映射的 `calls[]` 示例。真实双端映射在 `runtime_versions.gpu`、`runtime_versions.npu` 各填写 `torch`、`vllm`、`msprobe` 三个实际版本字符串。分别提交两份 inventory 时，每份用 `hardware` 标明本端，用顶层 `versions` 填写这三个版本。模型身份、原始质量报告、单题比较、预测记录、目标位置、前文和共同清单都进入单题计划。

```json
{
  "id": "layer0.proj", "kind": "module", "occurrence": 0,
  "gpu": {"owner": "model.layers.0", "name": "proj"},
  "npu": {"owner": "model.layers.0", "name": "proj"},
  "slots": [
    {"id":"x","role":"input","gpu":["input_args",0],"npu":["input_args",0]},
    {"id":"w","role":"weight","gpu":["parameters","weight"],"npu":["parameters","weight"]},
    {"id":"y","role":"output","gpu":["output",0],"npu":["output",0]}
  ],
  "cpu_reference":{"op":"linear","inputs":{"x":"x","weight":"w"},"output":"y"}
}
```

该示例适用于已经确认无 bias 的线性层。实际含 bias 时把它加入两端槽位和 CPU 实参。每个 `tensor-plan.json` 都由阶段生成，使用该文件的原始字节和 SHA256 启动采集。报告中的 `scope_uncovered` 提供已知未配对调用。关键字参数、标量、原地写后的参数、历史状态以及有效区域应在清单中逐项表达。只有已证明对目标行独立的张量才截取该行。注意力依赖的历史 K/V 需保留其逻辑范围。

## 客户 GPU 采集与交付

独立 GPU/NPU 张量比较需要第二遍预测和第三遍张量。先在 GPU 主机上用 `gpu_request` 重放冻结输入，将预测包交给 Token 阶段。Token 阶段使用导入目录中的 `token-bundle.json` 及其 SHA256。运行独立张量比较时，将张量阶段回执的 `plans[]` 所指计划带到 GPU。两台服务器可以分时运行。下例的设备号仅用于说明单机双卡，用实际选用的 GPU 顺序替换。

```bash
GPU_TOOL="$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts/gpu_collect.py"
python3 "$GPU_TOOL" --request "$GPU_REQUEST" --model "$LOCAL_MODEL" --devices 0,1 --output "$TOKEN_OUTPUT"
python3 "$GPU_TOOL" --request "$TENSOR_PLAN" --model-files "$GPU_REQUEST" --model "$LOCAL_MODEL" --devices 0,1 --output "$TENSOR_OUTPUT"
```

模型路径是 GPU 服务器本地的已核验权重。保留导出目录的相对结构，将 CLI 返回的索引及目录内所有子包、向量和原始张量一并交付。使用本地落点和实际文件摘要导入。单机 TP 的 `tensor-capture-package-v2` 索引绑定了调度器前向、接受事件、输出 rank 和逐 rank 原件。计划的 `topology` 记录两端物理卡顺序，`slots[].tp_layout` 分别列出两端每个 rank 的逻辑范围。复制张量、分片的全局区间、Q/K/V head 与归约前贡献范围都有独立身份。缺少布局依据、rank 或原件时在回执中保留缺口。若任一已核验分片超差，报告同时保留差异与缺口。

现有单卡应用也可以直接接入 worker。

在运行 vLLM GPU worker 的环境中使用已核对版本的 msProbe。将完整 Skill 放在该 worker 可见的位置，把 `$MIGRATION_SKILL_ROOT/skills/vllm-migration-execute/skills/verify-agent/scripts` 和 `$MIGRATION_SKILL_ROOT/scripts` 加入 worker 的 Python 模块搜索路径。前者提供 `verification.gpu_capture`，后者提供权重核验所用的 `model_cache`。在单请求评测代理已经把稳定题号、服务 trace 和 worker 内部请求 ID 绑定之后，使用下述上下文包住同一请求的整个 execute/sample 周期。适配器针对 vLLM V1 的同步 GPUModelRunner 接口，按真实调度、已接受前文、logits_indices 和采样结果定位前向。模型身份取实际加载权重清单的首轮协议摘要。

```python
from verification.gpu_capture import capture_request

with capture_request(runner, plan_ref, new_output_dir, case=case_key,
                     model_files=baseline_weight_and_config_sha256_map,
                     trace_id=http_trace_id, internal_id=engine_request_id) as bundle_path:
    run_bound_request()
```

`runner` 是已经加载模型的 worker 实例，`run_bound_request` 是客户现有的单题重放入口。输出目录必须是新目录。包内 `capture_seconds` 记录目标前向探针运行时长，`runtime` 交付的 `tensor_bytes` 与 `prediction_bytes` 分别记录实际张量和预测向量字节。采集端在目标前向安装 msProbe L0/L1 回调，筛选调用与槽位后才复制张量，保存真实 `.pt`、目标步两个预测向量、实际接受 ID 及带摘要的原生调用索引。在 GPU 机器外处理时，整体复制单题输出目录，保留内部相对路径。将 `tensor-bundle.json` 在当前机器上的绝对路径及 SHA256 加到独立阶段请求的 `evidence`。每题每端只提交一个有效包。包格式和 CPU 能力见[离线比较契约](../skills/vllm-precision-compare/references/tensor.md)。[msProbe 官方 vLLM 支持范围](https://github.com/Ascend/msprobe/blob/2a7355a05c76604b0624bdda096ae9b05936b01a/docs/zh/user_guide/dump/vllm_dump_instruct.md)

NPU 端核对 GPU 材料后，通过 `validator.py --action tensor-run` 重用冻结的原生评测请求和经过拓扑核验的采集会话。目标步使用同一份清单；L2、MindIE Debugger 和缓存观察器关闭。原生测评回执和本次单题评分独立留档。实际 NPU 部署还需具备同步 Eager worker 的采集能力。[NPU 采集契约](../../vllm-migration-execute/skills/verify-agent/references/runtime-capture.md)

## 续接与报告

独立数值比较的 `cases[]` 列出清单、GPU/NPU 核验、目标步复现、超限坐标及适用的 CPU 参考误差。

第三遍在两端分别核对同一题、同一前文和目标位置的第二遍记录。接受的 Token ID 须相同，原始 logits 和处理后概率使用第二遍的容差。任一端未复现时，查看该端比较回执；GPU 预测未复现会在启动 NPU 重跑前结束该题。提交的材料无法绑定题目时，可从报告的 `uncovered` 查询文件引用及原因。

维护源码仓的 `tests/` 中提供无设备验证生成器。在该仓库根目录使用已有 PyTorch 的 Python 环境运行以下命令，输出到新目录。它会构造第一遍质量证据、两端第二遍预测、正常与人工扰动的 GPU 张量、对照端张量，并调用公开的 Token 和 Tensor 阶段。仅有已安装 Skill 的使用方可用前述公开命令处理自己的证据包。

```bash
python3 -B tests/vllm-model-migration/tensor_stage_cases/build_tensor_stage_fixture.py --output "$NEW_FIXTURE_DIR"
```

查看输出的 `fixture-result.json` 和关联报告。阶段汇总按双端比较给出 `comparison_result`、`alignment_status` 和 `target_status`。任一题已证实差异即汇总为 `mismatch/fail`，缺项见各题回执。所有触发题均对齐时汇总为 `aligned/pass`，其余证据不足的题使汇总为 `insufficient_evidence/not_evaluated`。
