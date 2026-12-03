# 张量与算子对齐的离线比较

设 `MIGRATION_SKILL_ROOT` 为完整 `vllm-model-migration` 的安装根目录。使用有 PyTorch 的本地 Python 校验采集包并执行 CPU 参考；读取 `.npy` 还需要 NumPy。下面的命令将报告写到包外。也可用 `--work-root` 和 `--run-id` 指定独立运行目录。加 `--plan` 只检查请求形状及输出位置。

```bash
python3 "$MIGRATION_SKILL_ROOT/skills/vllm-precision-align/skills/vllm-precision-compare/scripts/compare.py" --action tensor --request "$REQUEST" --output "$REPORT"
```

## 输入与范围

`plan`、`gpu`、`npu` 是绝对路径和 SHA256 的对象。提供一端时执行该端实物预检，双端齐备时逐调用比较。可选的 `tensor_alignment` 接受 `atol`、`rtol` 两个有限非负字段。省略该对象、使用空对象或只提供一项时，按实际张量 dtype 补齐缺项。

`tensor-plan-v1` 绑定单题 `case={subset,sample_id}`、权重身份 `model_identity`、一基输出序号 `position`、`prompt_token_ids` 和包含 prompt 及前面所有已接受 Token 的 `prefix_token_ids`。每项 `calls[]` 指定唯一 `id`、`kind=module|api`、零基 `occurrence`、两端物理 `{owner,name}` 和共同的 `slots[]`。每个槽位以唯一 `id`、`role=input|weight|state|output` 及两端实际参数路径登记。位置参数、关键字、模块参数、多返回值和原地修改后的参数分别使用 `input_args`、`input_kwargs`、`parameters`、`output`、`post_input_args` 和 `post_input_kwargs`。输出路径按实际嵌套索引取值，例如 `["output",0]`。作用域须与该题异常位置对应的实际计算相符。

- **写出前切片**。每个槽位可声明 `capture_slice={"axis":0,"start":2,"stop":3}` 或分别提供 `gpu`、`npu` 区间。相对原始形状使用半开区间，采集包同时登记 `capture_slice`、`original_shape` 和实物 `shape`。比较器复核三者，不再次截取。
- **读取后对齐逻辑布局**。需要转换时声明 `transforms={"npu":[{"permute":[1,0]}]}`，每侧也支持 `{"slice":{"axis":0,"start":0,"stop":2}}`。按列表顺序执行。映射提供方负责证明维度和有效区语义，比较器核对索引合法性和归一化后的形状。没有对应依据的融合子图或状态应进入 `scope_uncovered`。
- **有语义依据的无穷值**。仅当该槽位的数学约定允许时设置 `allow_matching_inf=true`，例如使用负无穷屏蔽的注意力分数。默认将非有限值记录为异常。NaN 始终记录为异常。

显式 CPU 参考需要与现场标量参数相符，例如 `Torch.add` 的 `alpha`。已核验的实参与参考定义冲突时，CPU 项记为 `not_evaluated`，报告指出设备和参数。两端已取得的张量仍按既定规则比较。

## L0 如何复用当前环境的 forward

推理态 PyTorch 叶模块可随安装版本发现。worker 核实实例使用原生 `forward`，从构造签名读取可保存的标量属性，并记录类、实现摘要、参数和缓冲区。CPU 端按当前 `torch.nn` 的实际类、签名和摘要重建模块，以本次调用的输入执行。该路径覆盖直接委托给 PyTorch 函数、状态可完整还原的层，例如带非默认参数的 `Softplus` 和多通道 `PReLU`。已有的 `Linear`、归一化等描述继续使用原有读取方式。

对于单卡未量化 BF16 的合并门控 MLP，worker 记录本次父子调用、现场配置、父前向摘要、投影类型、融合权重顺序和计算精度。比较器从同一 forward、rank 和父调用下绑定权重，优先执行当前安装的 vLLM 父类 `forward`，其源码摘要须与现场一致。两次投影使用 CPU Linear 语义，融合激活按 FP32 执行并舍入回 BF16。无法取得匹配的 vLLM 父前向时，比较器用现场模型配置创建 Transformers 的 meta 模型，按模块路径找到原生 MLP，核验投影、SiLU、乘法和返回值的计算图，再绑定本次权重和舍入位置。此过程使用本地包，无需下载模型权重。独立比较 MLP 和从 Decoder 重算其子调用时使用同一参考。

`modules[].basis` 标识选用的路径，`reference` 记录上游包、版本、实现和源码摘要。比较超差后保留首次结果。布局不明、缺权重或子调用边界不符时，该调用进入 `uncovered`。旧采集包按原描述读取；对已具备完整 `qwen3.v1` 证据的新包，若 CPU 环境缺少匹配的 vLLM 实现且未安装 Transformers，可使用原有参考，报告记录 `fallback_reason`。符合相同投影、权重布局和舍入约定的新模型可直接复用；遇到新的融合算子、权重编码或模型路径映射时，需要补充相应的状态绑定和语义校验。

## Qwen3-14B 的模块级 CPU 重算

用固定 prompt 专项复核 40 层 attention 和真实分页缓存时，使用 [attention-replay 的采集与比较入口](../../verify-agent-plus/references/attention-replay.md)。

已有同一目标步的 L0 采集包时，可以单独执行 CPU 比较。将逐题诊断请求和采集包各自的文件引用填入 `REQUEST` 指向的 JSON，把 `REPORT` 指向一个新的输出文件。

```json
{
  "diagnostic_request": {"path": "/artifacts/npu-cpu-diagnostic-request.json", "sha256": "<诊断请求文件的 SHA256>"},
  "capture": {"path": "/artifacts/npu-cpu-capture.json", "sha256": "<L0 采集包文件的 SHA256>"}
}
```

```bash
python3 "$MIGRATION_SKILL_ROOT/skills/vllm-precision-align/skills/vllm-precision-compare/scripts/compare.py" --action module-cpu --request "$REQUEST" --output "$REPORT"
```

在报告中，`coverage.observed_module_calls` 是采集包里的模块调用条数，`coverage.compared_module_calls` 是得到 `pass` 或 `fail` 的调用条数。若后者为 0，先查 `uncovered[].reason`，再核对采集记录的 `reference_hint.kind`。若旧包全部标为 `unresolved` 且没有可用的重算描述，需要用新版 worker 重采该目标步。已有数值超限的调用见 `failed_modules`，可通过 `modules[].slots` 查看各输出槽位的比较结果。[目标步重采与续接](../../../references/tensor.md#客户任务与独立入口)

整段解码器的 `--action module-cpu` 重算使用 worker 签发的 `qwen3.v1` 描述，适用于单卡、未量化 BF16、同步 Eager、单请求的 Qwen3 稠密因果解码器。Qwen3-14B 有 40 层，隐藏宽度 5120，MLP 中间宽度 17408，每层有 40 个查询头和 8 个 KV 头，每头 128 维，输入嵌入和输出头分别持有权重。[Hugging Face 配置](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json) · [Transformers 实现](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) · [vLLM Qwen3 实现](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/qwen3.py)

| 实际调用 | CPU 重算及比较内容 |
| --- | --- |
| `AscendVocabParallelEmbedding` | 用 Token ID 和输入嵌入权重取行 |
| `AscendQKVParallelLinear`、`AscendMergedColumnParallelLinear`、`AscendRowParallelLinear` | 按现场权重执行投影，保留输出与偏置返回槽。组合模块按 Q/K/V 或 gate/up 的实际顺序分拆 |
| `AscendRMSNorm` | 支持 Q/K 头归一化、层归一化和携带残差的双输出 |
| `AscendRotaryEmbedding`、独立调用的 `AscendApplyRotaryEmb` | 按位置及实际 cos/sin 缓存旋转 Q/K；辅助模块使用现场的配对方式和计算精度 |
| `AscendSiluAndMul`、`Qwen2MLP` | 分别比较 SwiGLU 激活和由门控、升维、降维投影组成的完整 MLP |
| `Attention`、`Qwen3Attention` | 分组查询的因果注意力，以及包括 Q/K 归一化、RoPE 和输出投影的整段注意力 |
| `Qwen3DecoderLayer`、`Qwen3Model`、`Qwen3ForCausalLM` | 从各自输入重算残差、解码器层和最终隐藏状态。根调用的路径为 `@root` |
| `AscendLogitsProcessor` 和其实际接收的 `AscendParallelLMHead` | 使用输出头权重将选中的隐藏状态投影到词表。在 vLLM 中该权重由 logits 处理器使用，权重对象自身没有独立的 forward 调用 |

组合模块按本次 forward、rank、父调用序号和子模块角色取得状态，用自己的输入重新计算每个子步骤。共享 RoPE 可在不同层调用；父模块的参考计算始终使用 CPU 计算的中间输出。预填充和解码均使用本层当前输入产生的新 K/V，分块预填充和解码另需当前步之前的历史 K/V。报告将缺少历史、无法确认的父子关系或缺少原件记入 `uncovered`，继续比较独立调用。适配未覆盖 TP 多卡、量化、滑窗或非因果 Qwen3 变体。

## 实物与来源

`tensor-bundle-v1` 以 `hardware=gpu|npu` 和 `plan_sha256` 绑定冻结计划，包含同一题、位置、前文、模型、`forward_id`、`phase`、`rank` 和实际来源 `evidence_kind`。单卡独立包使用 `rank=0`。多卡时每个子包填写实际 rank，比较入口读取[本端总索引](#单机多卡-tp-原件)。从 prompt 最后一个有效位置预测首个输出时使用 `prefill`，同步 Eager 文本贪心路径中后续位置使用 `decode`。两端的本地前向 ID 独立。阶段入口还核对第三遍的 `prediction` 与第二遍异常。独立比较入口只负责实物及数值，使用方应先完成异常复现核验。

`tensors[]` 每项指明 `call`、`slot`、相对该包目录的 `path`、`sha256`、实际 `shape`、`dtype`（如 `bfloat16`）和 `layout="strided"`。支持单张量 `.pt`（`torch.load(weights_only=True,map_location="cpu")`）及 `.npy`（`allow_pickle=False`）。离散数据保持原 dtype；量化模块需要明确作用范围内的实际编码、比例等状态。稀疏、复数和 PyTorch 量化张量在当前比较器中记为未覆盖。引用路径不得越界或经过符号链接。

每个 TP 子包都须提供相对路径和 SHA256 绑定的 `native_index`。旧单卡计划未声明设备拓扑时，此项可选。提供该索引的包均核验其字节和前向身份。该文件的格式为 `tensor-native-index-v1`，记录实际设备、计划摘要、rank、前向 ID、张量清单和 `execution`。后者绑定 trace ID、引擎内部请求 ID、零基输出索引、输入 ID 与位置、实际预测行、同步 Eager 单请求条件、本端 rank 和 `world_size`。计划冻结了拓扑时，还须提交 `native_frame`，按计划的设备顺序核对本 rank 的物理设备。各张量记录包含 msProbe 的 `native_name`、`native_parent`、`occurrence`、实参 `argument` 和整个前向内的 `ordinal`。计划声明的 `scalar_args`、`arguments_complete` 也要与原生记录一致。提供 `native_frame` 时重读并核验其执行身份、有效行和张量清单。带原生索引的包使用独立采集目录，目录内递归发现的张量文件须与清单一致。

原生索引还需由目标 worker 记录 `execution.versions`。其中 `torch`、`vllm`、`msprobe` 三个实际版本字符串须逐项匹配计划的 `runtime_versions[hardware]`。

`evidence_kind` 记录每端采集来源。所有标签使用相同的计划绑定、字节摘要、dtype、形状和数值判定。

## 数值判定与 CPU 参考

双端浮点比较以 GPU 数值为参考。每个有限元素满足 `abs(npu-gpu) <= atol + rtol*abs(gpu)` 时通过。等于边界计作通过。整数、索引和布尔值逐项精确核对。有效区域为空时给出未评估。两端实物各自符合声明后，规范化形状或 dtype 仍不同时，记录结构性超限。逐槽报告的 `tolerances` 给出有效阈值。客户给出的浮点阈值覆盖对应默认项，显式零有效。

| 实际 dtype | 默认 atol | 默认 rtol |
|---|---:|---:|
| FP64 | 1e-7 | 1e-7 |
| FP32 | 1e-5 | 1.3e-6 |
| FP16 | 1e-5 | 1e-3 |
| BF16 | 1e-5 | 1.6e-2 |
| FP8 E4M3FN | s × 2⁻⁹ | 0.125 |
| FP8 E5M2 | s × 2⁻¹⁶ | 0.25 |
| 整数、索引、布尔 | 0 | 0 |

FP8 初值待实机校准。编码张量的实际值为编码值乘以本端反量化乘数。默认绝对容差中的 `s` 取 GPU 同位置乘数，无缩放时取 1。两个设备的乘数可以不同。槽位或张量记录可设置 `fp8_scaled: true` 声明需要比例。只有单侧使用缩放时，槽位可写 `"fp8_scaled":{"gpu":true,"npu":false}`。缺失时报告设备、调用和槽位。张量记录的 `fp8_scale` 可以是正数，或是例如 `{"block_shape":[2],"values":[0.5,2]}` 的逐块乘数。块形状和行优先的比例网格绑定落盘张量范围，与张量一起执行布局变换。FP8 模型中实际为 BF16 的张量使用 BF16 行。缩放接近 FP64 指数极限时，双端判定使用编码值与实际乘数的精确有理数运算，避免下溢把超限误判为零。

原生采集可在槽位用 `fp8_scale_source` 为需要缩放的每端绑定实际比例实参。例如 `{"gpu":{"path":["buffers","weight_scale"]},"npu":{"path":["input_args",2],"block_shape":[128,128]}}`。钩子从同一调用记录实际比例，标量比例直接读取，块比例须与原始形状的逐轴网格相符。

CPU 独立对照按调用配置 `cpu_reference`。例如线性层可用 `{"op":"linear","inputs":{"x":"activation","weight":"kernel","bias":"bias"},"output":"result"}`。这些名称须绑定本调用已核验的槽位。当前数学定义和实参如下。

| op | inputs | attributes |
| --- | --- | --- |
| `linear` | `x`、`weight`、可选 `bias` | 无 |
| `matmul`、`mul` | `a`、`b` | 无 |
| `add` | `a`、`b` | `alpha`，缺省为 1 |
| `silu` | `x` | 无 |
| `softmax` | `x` | 实际使用的 `dim` |
| `embedding` | `indices`、`weight` | 无 |
| `rms_norm` | `x`、`weight` | 实际使用的 `eps`，归一化维度为最后一维 |
| `layer_norm` | `x`、实际使用的可选 `weight` 和 `bias` | `normalized_shape`、`eps`，核对输入尾部的所有归一化维度 |
| `gelu` | `x` | `approximate="none"` 或 `"tanh"` |
| `scaled_dot_product_attention` | 稠密的 `q`、`k`、`v` 及实际使用的可选 `mask` | `layout`、`kv_source`、`dropout_p`、`scale`、`mask_kind`、`causal_alignment` 均须显式填写 |

对于普通注意力，先确认所选算子边界已经取得 RoPE 等上游处理后实际参与点积的 Q/K，以及按逻辑顺序展开、覆盖完整有效前文的 K/V。当前 CPU 数学参考接受 `layout="BHSD"`、`kv_source="full_prefix"`、单请求、相同 head 数、`dropout_p=0`。K/V 序列长度须等于该位置实际前文长度，decode 的有效 Q 长度须为 1。只看到本步 K/V 写槽、分页块号、滑窗局部历史、压缩状态或尚待展开的 GQA head 时，将该 CPU 输出记为未评估。GPU/NPU 两端已取得的张量仍可逐项比较。

无显式 mask 时填 `mask_kind="none"`，并将 `causal_alignment` 指定为 `"none"`、`"upper_left"` 或 `"lower_right"`。例如一个 decode query 面对两个历史位置，右下对齐能看两个位置，左上对齐只能看第一个位置。提供 mask 时填 `causal_alignment="none"`，用 `mask_kind="bool_keep"` 表示 True 位置可见，或用 `"additive"` 表示数值加在注意力分数上。掩码须含本次全部约束且能广播到实际注意力形状。若实际加性掩码含负无穷，在该 mask 的槽位上声明 `allow_matching_inf=true`。`scale` 的数值使用实际缩放，`null` 表示标准的 `1 / sqrt(head_dim)` 缩放。参考使用 CPU FP64 的 PyTorch math SDPA，长 query 按行分块，每块保留全体有效 K/V；需要兼容 `torch.nn.attention.sdpa_kernel` 的本地 PyTorch。[PyTorch SDPA 语义](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

浮点操作数在 CPU 上提升为 FP64，索引保留整型。两端实际输入、权重及所需状态逐项相等时，以同一输出分别计算 GPU、NPU 相对 CPU 的误差。输入已经不同则用两份实参各自重算，报告 `basis=per_device_inputs` 和 `different_inputs`。这项核验可指明本次调用相对其实际输入的误差。依赖范围无法核实的切片、缺少实参或尚未实现的 CPU 算子给出 `not_evaluated`。单个 `cpu_reference` 核验一个输出，其他输出在 `unassessed_outputs` 中列出。

## 回执

- 单端预检返回 `result=insufficient_evidence`，`missing_devices` 列出待补的设备。检查 `capture_status=complete|incomplete` 以及 `coverage.<端>.expected_slots/verified_slots/missing/issues` 后判断能否继续。零匹配和损坏的原件均留在覆盖清单中。
- 双端实物完整且全部通过时返回 `result=aligned, target_status=pass`。有任何已确认超限或结构差异时返回 `result=mismatch, target_status=fail` 并保留其余缺项。未确认超限且证据不全时返回 `result=insufficient_evidence, target_status=not_evaluated`。CPU 误差、偏离方向和未覆盖输出独立列在 `cpu_check`。
- 每个调用列出按输入、权重、状态、输出汇总的 `roles`、逐槽 `slots`、原件 `sources` 和双端执行序号。数值报告包含最大有限绝对误差、坐标、两端值、首个超限、超限数和比例、非有限计数及首个非有限位置。非有限数值使用字符串 `nan`、`inf`、`-inf`。双端可核实的实际调用顺序一致时，`first_exceedance` 指出已比较范围内最早的超限调用。`largest_error` 单列最大有限绝对误差。
- 正常写出报告返回 0；非法请求、计划或顶层来源身份错误返回 2。单个文件缺失或损坏写入覆盖清单，同一请求仍可查已完成的比较。

## 单机多卡 TP 原件

同卡数 TP 的每端提交 `tensor-capture-package-v2`。索引记录输出 rank 的全词表预测、同一次引擎接受事件与各 rank 子包的相对路径和 SHA256。每份子包的原生索引绑定物理卡、rank、执行前向和版本。比较器按计划槽位的 `tp_layout` 和实测 `logical_partition` 配对，并在超差记录中给出两端 rank 及逻辑位置。所有必需 rank、分片、副本和目标行均经过核验才能报告一致。两端 TP 大小不同时，第三遍回执记录拓扑缺口。

GPU 的 TP 包缺少部分 rank 时，如果输出 rank 的目标预测已与第二遍核对、至少一个槽位有可验证的张量，已有 `native_request` 的客户流程可以采集 NPU 同题张量。已确认的分片超差仍会报告；其余分片的缺项保留在覆盖清单中。输出 rank 的预测无法核实或没有任何可用槽位时，先补 GPU 证据。
