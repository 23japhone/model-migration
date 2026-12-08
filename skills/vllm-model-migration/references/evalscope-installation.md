# EvalScope 共用环境安装契约

客户用每个 `accuracy.datasets[].evaluator` 选择工具。只要任务包含 EvalScope，就按本页配置准备环境。混合任务中的 AISBench 使用独立环境。仅选择 AISBench 时，提供 `evalscope_install` 会得到配置错误。安装参数由 Agent 在内部 context 提供。

## 原版脚本与来源

[scripts/install_evalscope.py](../scripts/install_evalscope.py) 原样来自 `sglang-agent-profile` 仓库的 `vllm-ascend-performance-tuner/scripts/install_evalscope.py`，来源目录最近相关提交为 `0df047f2d6ac49bc7e04baa52a41c2cdc0ca14c4`，SHA256 为 `3b2aed60e2b73a7a8ae3a1db3f33a0219d9bf2159177303fa953ff9733ebadef`。副本未扩展；由回归检查字节摘要，纳入资源清单与完整 Skill 搬迁验证。

原脚本先解析基础 Python，创建或复用目标 venv，再执行 pip 安装 `evalscope[perf]`；包源固定为 `https://pypi.tuna.tsinghua.edu.cn/simple`。随后读取该 Python 的 scripts 目录、检查 EvalScope CLI 的 `perf --help` 所需选项、读取实际 EvalScope 版本。perf 帮助检查不证明精度 API、配置、数据集或评分兼容。

## 内部请求与参数

context 可选顶层对象 `evalscope_install`，字段如下。未提供对象等同空对象；下表默认值仅用于首次正式准备，续接逐字段继承原环境选择。未知字段、null、空字符串、错误类型拒绝；布尔值不能用 0/1 代替。

| 字段 | 类型 | argv | 默认值 |
| --- | --- | --- | --- |
| python | 非空字符串，解释器路径或命令名 | --python | 镜像内 /usr/local/bin/python3；历史宿主机模式为控制解释器 |
| venv | 非空路径字符串 | --venv | /data/evalscope-venv |
| version | 非空字符串 | --version | 不传，采用 pip 实际安装版本 |
| upgrade | 布尔 | true 时 --upgrade | false |
| dry_run | 布尔 | true 时 --dry-run | false |
| help | 布尔 | true 时 --help | false |

新客户任务默认在目标 Linux Docker 主机构建 CPU 镜像。可选内部 `context.evalscope_container.image` 指定具有 Python、venv 和 pip 的基础镜像，缺省为 `python:3.12-slim-bookworm`。安装选项的 Python 和 venv 路径在镜像内解释。打包的 Dockerfile 安装 CPU PyTorch、Transformers、tokenizers 和 Jinja2，再调用原版安装器。现场可在受信任的基础镜像 /opt/evalscope-wheels 预置一个匹配平台和 Python ABI 的 CPU torch wheel，以及可选依赖 wheel。默认从 PyTorch 官方 CPU 索引获取 torch，本地 wheel 或包源提供其余依赖。正式准备需要 Docker、可用的基础镜像和依赖包源。运行期按 inspect 返回的完整 image ID 和平台启动，禁止按标签回退。

准备阶段公开入口 `skills/vllm-migration-prepare/scripts/customer.py` 接收 `{"operation":"evalscope_environment","container":{},"install":{}}`。独立调用省略 container 时保留原宿主机安装接口。新客户任务无需修改 task.json。历史成功回执沿用原选择，切换执行位置须新 run-id。

获得环境后，通过 verify-agent-plus/scripts/catalog.py 运行 metadata_only 初始目录发现。请求中 runtime 使用环境回执的 runtime，evaluator_python 使用其 python；正式 prepared catalog 自动继承同一身份。

宿主机用标准库编排任务、绑定证据、检查输入文件摘要并调用 Docker。准备后的原生数据集目录检查、tokenizer 聊天模板渲染、token 计数、EvalScope 探测和正式 HTTP 评测均由评测镜像运行。推理服务在独立 NPU 服务容器内运行。评测作业按需同路径挂载 Skill、模型及数据为只读，挂载本次输出和缓存为可写，使用宿主机网络访问回环地址上的取证代理。L0 CPU 模块复算沿用采集容器中的 PyTorch。

## 每次执行、结果与恢复

新任务首次正式准备调用随包安装脚本。同一任务普通续接在绑定运行环境中核对解释器、venv、实际版本及可执行 CLI。显式 upgrade=true 重新调用原安装脚本。容器安装帮助读取原脚本，dry_run 复用它的 pip 命令构造逻辑，两者均可在宿主机直接查看。

| 参数 | 首次正式准备 | 同一任务续接省略时 |
| --- | --- | --- |
| python | 显式值，否则采用对应执行环境的默认解释器 | 继承创建 venv 的基础 Python；不能用安装结果中的评测 Python 代替 |
| venv | 显式值，否则 /data/evalscope-venv；规范化绝对目录 | 继承原目录 |
| version | 显式值，否则不指定 | 首次成功后传实际版本；此前沿用原版本要求（包括不指定） |
| upgrade、help、dry_run | 默认 false | 默认 false；不继承上次的 true |

省略整个对象、空对象、只传开关或部分环境字段均按上述规则补齐。首次正式安装前将基础 Python、venv、原版本要求及请求引用写入内部 `evalscope_install_selection`；即使安装失败或中间续接没有 context，也保留该选择。本次完整参数和开关保存在尝试请求中；首次成功以 `evalscope_environment` 绑定实际评测 Python、版本及容器 runtime。选择合成一次，先继承再检查目录边界，前置检查和执行共用同一结果。

正式安装已经开始后，显式改变基础 Python、venv 或版本要求须新 run-id。成功后只允许相同实际版本，upgrade=true 也同时传入这个精确版本；固定 EvalScope 不等于锁定所有依赖。本次选择冲突在安装前报告原值和本次值，不调用脚本、不使原绑定失效。

已有容器绑定时，按不可变镜像 ID 在容器内执行检查。已有成功绑定时，先用绑定 Python 做 30 秒只读核验，检查启动路径、sys.prefix 与实际 EvalScope 版本，保存 stdout、stderr、argv、退出状态及超时信息。Python 启动路径原样保留，不将其符号链接解析成系统解释器。确认环境消失、venv 路径被重定向或身份变化时永久标记绑定 invalidated，要求新任务，不先重建或恢复原版本来掩盖变化。超时、权限不足、非零退出或异常输出只表示无法核验，保留绑定并阻塞环境，不自动重试。普通续接使用已核验的环境。显式升级单独记录候选镜像及结果。新镜像 ID 需以新 run-id 使用，原绑定通过只读核验后仍可普通续接。

调用总超时 1800 秒，保存 `evalscope-install.stdout.log`、`evalscope-install.stderr.log`、`evalscope-install.process.json`（argv、退出码及超时/取消信息）；沿用现有敏感文本处理。stdout 允许前置 pip 日志，只解析末尾完整 JSON。退出码 0、status=success、实际版本有效且返回 venv/Python/CLI/package 与配置一致才准备完成。返回 python、venv、evalscope_executable、evalscope_version，并适配 `versions.evalscope`。精度请求与 catalog 使用同一 Python 和实际版本，不额外查询 latest。

help 优先于 dry_run；两者只返回帮助或安装预览，准备和客户回执均 status=not_run，不产生环境就绪结论，不启动模型、数据准备、部署、精度或交付。预览省略的环境参数使用继承值；允许明确预览其他目标，并提示正式执行须新任务。不运行绑定探测、不建立或修改选择/绑定，独立 `environment_preview` 回执不覆盖成功的 `environment` 回执。历史证据不足以恢复参数时阻塞预览，不能转入业务或猜默认环境。迁移 --plan 只检查客户 JSON，不读取 context、不调用安装或探测、不创建证据目录；准备 --plan 也不调用脚本。

正式安装异常、退出非零、缺失/错误结果、路径不符或超时均保留证据并阻塞环境步骤，不自动重试、切换环境或删除部分安装。已有绑定时，安装失败后再只读核验一次，确认部分安装改变环境就使绑定失效；无法核验则同时保留安装失败和探测诊断。独立资产步骤继续，精度及交付等待环境成功。输入类型错误、目录越界、共享证据损坏、证据写入失败或取消遵循现有停止边界。

历史原版安装流程的回执，只有请求、成功结果和实际绑定相互一致，且能确认原基础 Python 时才恢复安装选择。缺请求、基础 Python 无法确认或证据不一致时要求新 run-id，不从目录或评测 Python 猜配置。更早的 selection/自动发现回执仍要求新任务。绑定一旦失效，后续恢复原版本不能解除，也不能复用旧精度结论。其他依赖的完整 freeze 和源码探测不属于该绑定；原生精度执行阶段继续核验配置、数据、tokenizer、服务、API 与结果证据。

## 性能交接与依赖

准备回执的 `result.performance_handoff` 记录实际 `benchmark_python`、`venv`、`evalscope_executable`、`evalscope_version` 与 PATH。容器模式额外记录 `runtime.kind=docker`、`image_id`、`platform`。准备、续接核验、精度及性能调用同一镜像身份。三个客户交付 JSON 的字段沿用原契约。安装、评测和性能启动按串行约定执行。

## 性能启动前只读核验

总 Skill 的 [check_evalscope_handoff.py](../scripts/check_evalscope_handoff.py) 接收 --request、--work-root、--run-id、--plan。内部请求仅含以下字段；路径和摘要须替换为同一客户任务的真实回执，run-id 必须一致：

```json
{
  "customer_manifest": {
    "path": "/包外/证据根/customer-001/customer-workflow/attempts/实际尝试/customer-manifest.json",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  }
}
```

```bash
python3 "/实际资源/scripts/check_evalscope_handoff.py" \
  --request "/包外/evalscope-handoff.request.json" \
  --work-root "/包外/证据根" --run-id customer-001 --plan
```

--plan 只检查请求形状和输出安装边界，返回 not_run，不读取 customer_manifest 或其他引用、不探测环境、不创建运行目录。去掉 --plan 后才执行正式核验：

1. 核对客户 task/run 身份、摘要引用、completed 环境步骤、正式安装请求、成功结果、安装选择和未失效的实际绑定。预览、缺证据、摘要变化或字段不一致均阻塞；不从当前 shell 或默认目录补造环境。
2. 用绑定的 Python 读取 sys.executable、sys.prefix、EvalScope 实际版本、sysconfig scripts 目录。Python 启动路径原样保留，不 resolve 为系统解释器；venv 或 CLI 被重定向到其他环境时拒绝。
3. 容器模式在绑定镜像中按容器 PATH 解析 evalscope；历史宿主机模式按当前调用进程 PATH 重新构造候选环境，解析 evalscope，要求绝对路径与绑定 CLI 相同，再调用该 CLI 的 perf --help，核对原安装脚本要求的选项。每个子进程超时 30 秒；使用 argv 列表，不执行 shell 激活。
4. 发布前重核所有来源。成功输出 status=ready、performance_handoff、sources 和 manifest；sources 使用原有 {path, sha256} 格式关联客户回执、task、安装请求/成功结果及适用的初始选择。

来源及输出边界通过后，每次正式核验在 work-root/run-id/evalscope-handoff/UUID 保存独立 request.json、handoff-check.json、proposed-environment.json、CLI 解析观察以及每个已执行探测的 argv/stdout/stderr/退出码、超时或取消信息。输出不能侵入 Skill、输入、模型/数据或 venv。原客户回执、安装选择和环境绑定保持原始字节；本入口不使旧回执就地失效，也不安装、重建、降级或重试。

确认身份变化返回 blocked、reason_kind=identity_changed、new_run_required=true，必须新任务。超时、权限、非零退出、异常输出或缺 perf 选项返回 blocked / unverifiable，只表示无法核验；无有效交接则禁止性能启动。来源缺失或不一致为 evidence_invalid。证据不可写或取消为 failed。退出码：0 为 ready 或计划 not_run；1 为证据失败/取消；2 为请求形状或输出边界无效；3 为来源或运行环境阻塞。

容器模式下，ready 的 `performance_handoff.launch` 包含可直接使用的 Docker argv 前缀。它记录内层解释器或 CLI、镜像 ID、运行平台和容器环境。若客户三文件已导出，核对导出回执与三个文件摘要后，前缀也挂载交付文件和 benchmark_plan 的 tokenizer，以原绝对路径只读访问。两组 argv 的工作目录为 launch.work_dir；相邻的 launch.output_dir 在容器和宿主机同路径可写，对应 benchmark_plan 中的 ../outputs。独立消费者可以直接核对 CLI：

```python
import json
import subprocess

with open("handoff-check.json", encoding="utf-8") as stream:
    ready = json.load(stream)
assert ready["status"] == "ready"
launch = ready["performance_handoff"]["launch"]
subprocess.run([*launch["evalscope_argv"], "perf", "--help"], check=True)
```

历史宿主机模式使用 ready 的 benchmark_python 和 env 启动性能进程。记录实际 Python 和 EvalScope 命令路径。需要额外脚本或输入时，可放进这次核验独占的 work_dir 再启动。

本仓不运行性能任务，不修改性能插件；正确传递环境由 Agent 调用流程落实。ready 只证明这次环境交接就绪，perf 帮助检查也不证明精度或性能业务兼容。只有两端实际进程证据齐备才验收共用成功。保护范围为 Python/venv、CLI 路径和 EvalScope 版本；不新增全部发行包快照、依赖锁或自动还原机制，不能称为锁定全部依赖。
