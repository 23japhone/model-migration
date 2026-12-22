---
name: verify-agent
description: 在授权目标环境部署或核验 vLLM-Ascend 模型服务，复验最终载体注册、真实权重、NPU worker、文本/chat/完整 SSE 及所需图像功能，交付服务身份与证据。功能验证不替代正式精度或性能测试。
---

# vLLM-Ascend 部署与功能验收

接收显式模型资产、运行载体、源码/版本身份、设备、端点、启动配置、功能用例及保留策略。缺失会改变运行目标的输入先补齐；没有默认模型路径、TP、设备、端口、量化或 trust_remote_code。只执行用户已授权的部署范围。

客户流程通过本任务的 `scripts/customer.py` 发现主机、镜像源码及运行路径、计算容量。新部署及失败续跑先执行 `observe capacity=true`，再将本次观察引用与允许范围内设备交给 `allocate`；不使用 context 的旧空闲状态。同名且已退出的容器经精确身份及状态复核后自动非强制删除，其他状态保留绑定完整身份的删除授权。自动路径不额外询问用户；字段及调用见[客户观察契约](../../../../references/customer-observations.md)。实际服务启动、复核及停止仍只走本任务公开能力。

客户 allocate 自动指定 idle_first_shared，优先空闲卡，必要时按逐卡预算共享占用卡；独立未指定策略的请求保持独占。verify 通过可选 npu.allocation 绑定分配回执，两次启动前复核固定预算；运行后的复核允许同卡外部进程，但保持自有 worker 的完整归属检查。详见[共享部署契约](../../../../references/customer-observations.md#空闲优先与共享部署)。

已声明量化权重的部署按验收请求和每个 TP rank 记录实际实现。配置示例和结果判读见[量化模型部署验收](../../references/quantized-deployment.md)。

## 执行步骤

1. 读取[请求与交接契约](references/contract.md)。消费准备清单、支持度及必要适配/注册证据，核对实际 config、完整权重和运行环境。将目标解释器实测的完整 vLLM 版本填入 `runtime.versions.vllm`。Docker 部署使用实际部署镜像的观察结果，最终载体按该值复核。独立调用可以提供等价显式身份，不冒充已有交接。
2. 将已批准的适配纳入最终载体。需要构建时固定整个 context 和 Dockerfile 内容；记录基础与实际 image ID。已有派生镜像须逐文件核对，不能把本地 diff 当作容器中已生效。配方方法见[运行说明](references/recipes.md)。
3. 在目标环境使用完整资源副本；远程执行沿用已授权连接，不另建 SSH 调度。不得要求安装维护后端。先执行 --plan，再执行本次 verify。
4. CLI 在最终载体先查询物理卡、逻辑卡和进程索引映射，再以同一有效环境执行运行检查、vllm-model-register 的公开 check.py 和服务启动。查询缺失或冲突必须阻断；不能固定将物理号写入 ASCEND_RT_VISIBLE_DEVICES，也不能自动换成 privileged。随后启动 owned 服务或核验 borrowed 服务，HTTP 200 不能代替真实模型功能。
5. 逐项核验协议并保存原始响应和完整 SSE。图像用例须使用不同的真实图片。答案已预先确定时，`exact` 要求完整匹配，`exact_or_review` 将未命中的回答交给 Agent。开放语义使用 `review`。待复核时 success=false。Agent 阅读待复核用例的原始问题、完整回答及适用的图像，用绑定原报告及响应 SHA256 的 review 请求逐项提交结论和理由。
6. 交付实际源码、镜像、资产、命令、载体、监听者、NPU worker、请求/响应和服务状态。成功默认 keep；需要临时停止时显式选择 stop。borrowed 不自动停止，资源不足不得清理其他任务。

```bash
python3 /实际技能目录/scripts/verify.py \
  --request /目标环境/verify.request.json --work-root /包外运行根 \
  --run-id 本次标识 --plan

python3 /实际技能目录/scripts/verify.py \
  --request /目标环境/verify.request.json --work-root /包外运行根 \
  --run-id 本次标识
```

公开入口另支持 --action review、--action stop 和只读 --action inspect-devices，沿用相同四个参数。详见契约及[输入模板](assets/request.example.json)。计划不读目标资产、构建镜像、启动服务或创建运行目录。实际执行的每次尝试写入独立目录。

需要为后续精度采集准备 msProbe 时，在同一 verify 请求声明可选的 `worker_capture`。普通自有部署也会[准备调试包并记录安装回执](references/contract.md#调试依赖自动准备)。从最终部署交接核对准备回执、配置摘要及服务终态，见[采集准备契约](references/contract.md#msprobe-采集准备)。对有真实进程就绪证据的单卡同步 Eager retained 服务，用 `capture-one` 采集单条文本请求，再用 `capture-read` 按输出序号回查全部解码层。见[Eager 采集与回查](references/contract.md#eager-单请求采集与回查)。

## 证据与失败边界

- 新建 Docker 服务时，就绪探测逐轮核对本次 vLLM 启动进程状态。若进程提前退出，查看 `service` 步骤诊断中的退出码或信号、日志末尾及完整日志路径；进程仍在加载时按请求的就绪时限等待。[启动失败回执](references/contract.md#docker-服务就绪前的退出)
- 共同结果 schema_version=1.0，保留 success、summary、detailed_report、report_path。success 来自本次所有必需检查；协议失败或语义待复核时不能为 true。
- 使用完整 container ID、image ID、StartedAt 或 Linux PID/starttime/进程组身份；新建容器额外绑定 owner nonce。不以名称、模型名、端口或主进程退出推导资源已释放。
- 在请求前后核对API与NPU worker的PID/starttime，变化时不能交付成功。Docker短检查采用独立任务身份及Linux subreaper边界，取消先清理自有派生树，再退出客户端，不停止borrowed模型服务。
- 每项用例独立保存失败和原始响应；输入、运行载体或注册前置失败会阻塞依赖项。取消和超时只清理本次拥有且身份未变的资源。禁止全局 pkill。
- 最终报告写入失败不能报告成功；输出诊断并保留已有证据。失败不自动换模型、升级环境或进入异常修复链。
- 无效usage归档为单用例失败；SSE实际用量参与prompt覆盖判断。三种操作均保护完整安装资源根。停止期间取消仅恢复一次有界清理，保存failed终态与真实资源结果，borrowed不停止。
- 本实现核验单机 Linux /proc 与 host network 的端口归属；其他网络方式先明确适用方法，不能绕过检查。正式数据集精度、性能、多机、音频/视频及其他未经实测组合分别保留为未验证。

## 正式评测请求的采集会话

`--action capture-session` 提供 check/begin/arm/seal/end/status，以及按响应查询的 graph-trace 和 batch-trace。调用方持有绑定控制进程启动身份的持久租约；单请求在转发前 arm，独立批次会话在并发转发前统一 arm，各成员收到响应后分别 seal，采集侧不发对照或额外请求。实际前端观察请求/响应 ID，worker 覆盖到 compute_logits，按调度器接受结果建立 Token 索引。来源不明、控制进程变化或活动请求未结束时保留现场并拒绝覆盖。V1 单 Token decode 可以选取一个输出序号，按自动识别的文本层清单回查各层边界、普通注意力 K/V 和 GDN 两种状态，见[缓存观测](references/runtime-capture.md#从一次-decode-回查层缓存)。单卡跨请求缓存命中可显式使用 `cache_capture.prefix_reuse=true`，按 prompt 位置分别回查生产请求原值和消费请求的真实前向，见[跨请求前缀缓存命中](references/runtime-capture.md#跨请求前缀缓存命中)。单请求冷前缀下可在 arm 选择 `cache_capture.mode=full_request`，从时间线按 prompt 位置、前向或输出 Token 查询每层数值，包括无输出的分块。见[完整请求回查](references/runtime-capture.md#从完整请求回查每次前向)。单卡 Eager 的 MLA 层可分别查询压缩 KV、位置分量及融合算子输入，见[MLA 缓存字段](references/runtime-capture.md#单卡同步-eager-的-mla-缓存)。仅需预测时，单卡或单机纯 TP 的文本贪心请求可用 [token_prediction 采集](references/runtime-capture.md#仅采集单题的-token-预测) 导出完整词表 logits、规则处理后的概率和实际输出。结束会话不停止模型服务；详见[契约](references/contract.md#正式评测采集会话)。

调用方也可直接控制单条请求，不需要 GPU 基线或评测器；准备依赖、会话请求形状、输出引用与第二个 Token 的查询方法见[运行时采集工具](references/runtime-capture.md)。

需区分同一物理前向中的多个文本请求时，在单卡同步或显式异步调度的 Eager 会话中按需选用 `batch_joint` 保存成员原值，或选用 [batch_identity](references/runtime-capture.md#查询同一次前向中的多个请求)。按成员分别回查实际输入、行区间与接受结果。

单机张量并行的运行时采集使用 `capture-session`。按 Token 查询本地分片时使用 `capture-read` 的 `rank` 字段，见[多卡采集契约](references/runtime-capture.md#单机张量并行联合采集)。

单卡 ACLGraph 文本服务需要原生张量或全层缓存快照时使用 `msprobe_pytorch_aclgraph` 适配器。通过 `capture-read` 回查每个前向的实际图重放、msProbe 原件和全层状态快照。部署模式、预算与查询字段见[图模式采集契约](references/runtime-capture.md#单卡-aclgraph-文本请求)。

单机多卡同步 Eager 会话也可按 SSE 事件、图像、视觉或文本层回查。单图、流式和固定 seed 采样的双卡实测范围见[生成与回查示例](references/runtime-capture.md#双卡图文流式与固定-seed-采样)。

客户可在独立的 NVIDIA GPU 主机执行 `scripts/gpu_collect.py`，为客户 Token 对齐逐题重放 GPU 预测。独立 GPU/NPU 张量比较还可用此工具采集定点张量。该命令接收精度阶段导出的请求或计划，支持单卡及单机纯 TP。Token 预测默认逐题同步，可选受控同步或异步混批，执行模式可选 Eager、CUDA Graph FULL 或 PIECEWISE。独立 GPU 定点张量使用同步 Eager 单请求。`scripts/gpu_http_quality.py` 按正式评分响应封存 GPU 批次和各 rank 的前向记录，图服务另核对 replay。设备选择、可搬运结果和续交示例见[客户 GPU 采集](references/gpu-collection.md)。

NPU/CPU 首差诊断通过同一正式会话，在指定前向采集模块输入输出，再按已失败的模块调用筛选原生 API。单机纯 TP 会保留各 rank 的局部输入、输出和执行身份。[模块与 API 采集契约](references/contract.md#npucpu-首差的模块与-api-采集)

单机纯 TP 的 FULL 和 PIECEWISE 文本服务可在普通 HTTP 评测后，按实际响应 ID 使用 graph-trace 查询各 rank 的真实图重放。启用受控连续批处理时，batch-trace 还可按同一响应查询成员、有效 Token 范围和在途提交。定向 arm 选择 token_prediction 时，封存结果带相同的图证据和输出 rank 的全词表预测。[按实际 HTTP 响应查询图重放](references/runtime-capture.md#按实际-http-响应查询图重放)
