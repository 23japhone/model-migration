# 从准备到模型迁移的检查与重试成本

直接运行客户入口会在创建客户运行目录之前检查已提交的观察。Agent 也可以单独执行以下只读命令。两条路径使用同一组观察检查。

```bash
python3 scripts/migrate.py --task /work/task.json --context /work/context.json \
  --work-root /work/results --run-id migration-1 --check-context
```

观察字段矛盾返回 `invalid_input` 和退出码 2。每个 `issues[]` 包含字段位置、期望值、实际值和判断依据。只读检查通过返回 `not_run` 和退出码 0，尚缺观察或存在客户意图冲突返回 `blocked` 和退出码 3。正式运行可以继续发现缺失的资料。实际重试使用原 task、work-root 和 run-id，通过 `--resume /work/.../customer-manifest.json` 继承已完成步骤。

| 阶段与源码 | 核对内容 | 处理方式和理由 |
| --- | --- | --- |
| 客户输入和观察，`scripts/customer_workflow/context.py` | 客户 JSON、prompt 冲突、任务来源、证据摘要、资产与输出目录边界 | 保留。防止使用另一任务的资料或把输出写入资产目录。已提交的观察矛盾集中返回 |
| 模型准备，`model_prepare/assets.py` | 来源复核、完整权重集合、配置、索引与分片对应、文件大小和摘要 | 保留首次内容校验。对相同任务和运行标识，用宿主启动身份、解析路径、链接与文件的设备号、inode、大小、mtime 和 ctime 复用摘要。仅为声明了 Git blob 身份的文件计算 SHA-1 |
| 镜像准备，`image_prepare/request.py`、`docker.py` | 镜像来源、实际 image ID、平台、预期 digest 和声明的硬件系列 | 保留实际身份及已知冲突检查。固定 ID 的本地 `reuse` 镜像可省略官方 URL、上游引用和未声明的硬件系列。来源及支持情况如实记录 |
| 版本与支持，`migration_prepare/review.py`、`model_precheck/routing.py` | 官方版本、平台、硬件和软件栈材料，目标架构的注册与实现 | 本地固定镜像缺少官方覆盖时，可用同一镜像内两个安装包的源码快照进入 `runtime_trial`。官方支持保持待证实。显式失败、损坏材料、缺实现、镜像不一致仍阻塞 |
| 评测环境，`customer_workflow/evaluation/lifecycle.py` | venv、解释器、EvalScope 版本及 CLI | 首次准备和显式升级调用原安装脚本。续接成功回执时只核验实际绑定，省去 pip。环境漂移保留诊断。可用 `observations.tokenizer_python` 指定现有 Transformers 解释器 |
| 数据准备，`dataset_prepare/native_layout.py` | 原始格式、配套 split、子集、可评分答案、来源摘要和所选行 | 保留。C-Eval/GSM8K 相同源内容与 split 共用评测目录，每个子集仍按自己的选择、数量和顺序生成回执 |
| 原生 catalog 与功能输入，`runtime/evalscope/catalog.py`、`verification/customer/functional_inputs.py` | 真实 loader、所选样本、分词器、聊天模板、最大输入长度和上下文预算 | 复用已绑定数据、选择、模型文件、解释器与包安装身份的结果。数据、模板或版本变化重新计算 |
| 源码预检，`model_precheck/runner.py` | 源码根和 Python 文件摘要、registry、实现类、dtype、量化、模态及适配范围 | 保留支持路线判断。复用规范化请求、逐文件摘要及相同源码与架构的注册表解析结果 |
| 卡、容器与端口，`customer_workflow/runner.py`、`verification/runtime/carrier.py` | 卡数、显存与共享策略、端口、占用进程、同名容器身份与替换授权 | 每次读取现场状态。卡池大小不能确定最终 TP。只有提供了匹配实际 TP 的通信资料，才要求配套环境变量。在容器替换前完成部署请求编译 |
| 最终载体，`verification/runtime/inspection.py`、`registration.py` | 已启动容器实际包版本、文件、可见卡、注册目标/实现与最终镜像来源 | 能证明真实只读 bind 覆盖模型，且容器文件状态匹配宿主内容时，免去容器内重复哈希。缺证据按原路径读文件。自有新容器在镜像、导入环境、资源与注册请求相同的严格条件下复用成功注册证据 |
| 服务启动，`verification/runtime/carrier.py` | 原生参数、真实权重加载、启动进程状态、就绪响应、服务模型名与 root | 保留真实启动与日志证据。对客户额外参数可先用实际镜像产生的原生选项表检查，最终载体在支持该接口时调用原生解析器 |
| 功能和交接，`verification/runner.py`、`execution/runner.py` | text、chat、stream、协议、语义、监听进程和 worker 的卡归属与启动身份 | 三个接口分别检查协议并匹配[固定题目的完整答案](customer-observations.md#功能输入与生成预算)。全部命中且其余必需检查通过时直接完成迁移。仅有语义待复核时，Agent 逐条判断未命中的回答，再按 [finalize 契约](../skills/vllm-migration-execute/references/contract.md#finalize-请求)续接。交接时复查活动进程、解释器、库与卡归属，复用已绑定的设备映射。 |

## 镜像相关的可选观察

使用 verify-agent 的 `operation=image` 时，若配方需要额外启动参数，可同时传 `inspect_cli: true`。Agent 将产出的 `image-observation.json` 以 `{path,sha256}` 引用放入 `deployment.image_observation`。原生解析器成功返回选项表时，同一镜像不支持的选项会一并列出。旧观察缺少选项表，或当前版本未公开可用的解析器时，仍需通过真实服务启动验证。

特定 TP 和硬件确有通信变量要求时，可将已核实资料整理为 `{"tensor_parallel_size":2,"required_env":{"变量名":"实际要求的值"}}`，以 `{path,sha256}` 引用放入 `deployment.communication_requirements`。运行会用实际分配的 TP 对照 `deployment.runtime.env`。缺少这份资料时沿用真实通信结果，无通用双卡变量表。

缓存仅供本次客户任务使用。单独调用原子 Skill、改变 run-id、宿主重启、证据缺失或不能证明挂载和文件仍相同时，按相应检查重新取证。复用内容摘要后仍与冻结清单比较，内容变化会使旧资产回执失效。
