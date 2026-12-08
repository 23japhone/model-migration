# 已声明量化模型的部署验收

每个必需生成请求都须通过协议和语义检查。每个 rank 还须提供该请求产生已接受 Token 的前向及其中实际调用的量化层。结论适用于本次模型快照、镜像、计算 dtype、物理设备、TP 和执行模式。

## 准备资产与请求

1. 对原权重执行 `vllm-model-prepare` 的 `full` 准备。保存模型回执中的 `asset.files`、`asset.weights.files` 和 `asset.metadata.quantization`。解析器读取根或子配置的 `quantization_config.quant_method` 以及 ModelSlim 的 `quant_model_description.json` 逐权重格式。矛盾声明会阻塞部署。模型名称、目录后缀和 KV Cache dtype 均不足以声明权重量化。
2. 预检请求的 `model.quantization` 填写准备回执中的 `method`。计算 dtype 取目标模型、硬件和镜像共同支持的值。固定镜像的版本材料不足时，沿用现有 `runtime_trial` 条件。
3. 客户入口 `migrate.py --task` 自动生成验收请求。把 `environment.execution_mode` 设为 `eager`、`FULL` 或 `PIECEWISE`，由内部 context 的部署配方给出 dtype 和启动参数。完整流程见[客户执行契约](../../../references/customer-observations.md)。
4. 单独验收部署时，从[阶段请求](../assets/stage.request.example.json)和[验证请求](../skills/verify-agent/assets/request.example.json)填写真实路径和摘要。把完整声明原样复制到 `verify.model.quantization`。下例对应原始配置的 `quantization_config` 只有 `quant_method` 一个字段。带 block size、忽略层或子配置时，复制该模型实际准备回执中的声明。

```json
{
  "method": "fp8",
  "sources": ["config.json:quantization_config"],
  "layers": {},
  "configs": {"config.json:quantization_config": {"quant_method": "fp8"}}
}
```

镜像支持自行解析配置时可省略 `--quantization`。显式指定该参数或 `-q` 时，值须与声明一致。客户流程对 ModelSlim 描述文件补入 `--quantization ascend`，逐层核对实际实现、低位权重存储和目标镜像注册的 scheme。混合模型的 `FLOAT` 层单独记录。ModelSlim 注册机制见[上游设计](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/Design_Documents/quantization.md)。

## 在目标机执行

| 配方 | 启动与观察参数 |
| --- | --- |
| Eager | 使用 `--enforce-eager`。仅验收部署时用 `worker_capture.adapter=quantization_eager`。镜像支持时使用 `--no-async-scheduling`，也可设置 `worker_capture.probe_sync_scheduling=true` 让目标解释器探测开关。 |
| FULL 或 PIECEWISE | 使用 `--compilation-config '{"cudagraph_mode":"FULL"}'` 或对应的 `PIECEWISE`，加 `--no-async-scheduling --no-enable-prefix-caching --max-num-seqs 1`。采集器为 `msprobe_pytorch_aclgraph`，仅需部署观察时设置 `native_dump=false`。 |
| 单卡与单机纯 TP | 填写实际 `npu.devices` 和对应的 `--tensor-parallel-size`。图多卡使用 `--distributed-executor-backend mp`。各组合独立运行并保留回执。 |

显式指定计算 `--dtype`。量化模型接受 `bfloat16`、`float16` 和 `float32` 作为候选，运行时仍核对实际 dtype。为自有服务配置 `worker_capture.output_root`，Docker 使用唯一可写挂载映射该目录。采集目录与只读模型目录、Skill 安装目录及阶段运行目录分开。下方是 Eager 验证请求的 `worker_capture` 字段。

```json
{
  "adapter": "quantization_eager",
  "output_root": "/data/acceptance/quant-observations",
  "probe_sync_scheduling": true
}
```

在目标机进入完整的 `vllm-model-migration` Skill 目录，其中包含 `SKILL.md`、`scripts/migrate.py` 和 `skills/`。将请求文件和包外运行目录替换为目标机上的真实绝对路径，避开符号链接，并填写本次运行标识。`--plan` 只检查顶层输入与输出路径。第二条命令启动服务并执行功能用例。

```bash
stage=skills/vllm-migration-execute/scripts/execute.py
python3 -B "$stage" --request /data/acceptance/stage.request.json \
  --work-root /data/acceptance/runs --run-id quant-eager-tp1 --plan
python3 -B "$stage" --request /data/acceptance/stage.request.json \
  --work-root /data/acceptance/runs --run-id quant-eager-tp1
```

已有准备阶段和迁移模板时，也可从[仅部署的总入口请求](../../../assets/entry-deployment.example.json)运行 `migrate.py --request`。输入变更后重新计算引用的 SHA256。

## 判读与留存

打开阶段输出的 `manifest`，从 `tasks.verify.receipt.path` 读取原始 `verification-manifest.json`。检查 `conclusions.quantization`、`functional_protocol` 和 `semantic`。图请求另查 `graph_execution`。若原始报告的 `semantic` 为 `review_required`，按[阶段复核流程](contract.md#finalize-请求)完成复核，从新阶段清单的 `tasks.verify.review` 查阅语义结论。所有必需项通过且阶段为 `completed` 后，该组合完成验收。

| 量化结论 | 含义与定位 |
| --- | --- |
| `pass` | `evidence.quantization` 指向 `quantization.json`。核对原始声明、模型文件摘要、运行载体、dtype、各 rank 实现及存储，再用 `cases[].response_id`、`ranks[].forward_id` 和 `layers` 定位到实际调用。图模式另有重放的 `graph_ids`。 |
| `fail` | 正面证据显示量化关闭、可观察层整体退回浮点、方法或 dtype 冲突、逐层实现矛盾，或请求切换执行模式。检查量化报告的 `reasons` 及对应 worker。 |
| `not_evaluated` | 缺失必要证据，例如镜像挂点不可观察、嵌套配置未绑定实际模块、TP 缺 rank、编译后的量化调用无法关联到重放，或缺少功能响应。查看子报告的输入错误、采集准备原因和当前阶段。 |

保留阶段、验证、原始响应、worker 观察目录和部署交接。复用时会重读量化报告与原始响应并核对摘要。预热调用、加载日志、HTTP 200 和历史非量化成功回执均不足以单独完成验收。数据集质量、性能及量化算子的 CPU 数值参考分别使用其对应流程。
