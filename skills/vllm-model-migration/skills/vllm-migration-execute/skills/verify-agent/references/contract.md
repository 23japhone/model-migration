# 请求、结果和资源交接

脚本在目标执行主机运行，Python 3.10+，自身仅依赖标准库。目标解释器需要实际 vLLM/vLLM-Ascend/torch-npu；Docker 方式另需 Docker CLI，NPU 和监听者归属检查需要 Linux /proc 读取权限及 npu-smi。执行命令使用 argv，不执行拼接 shell。HTTP检查在独立CLI主线程使用POSIX总时限，覆盖慢速头部/正文并恢复原timer；不在后端线程中嵌入本模块。

## verify 输入

顶层 `schema_version` 为 `1.0`，必需字段包括 `model`、`runtime`、`service`、`registration`、`npu`、`required_features` 和 `cases`。可选字段包括 `build`、`handoffs`、`api_key_env`、`worker_capture` 和 `debug_tool_install`。未知字段拒绝。模型与构建清单使用各自根目录内的相对路径，其余路径按字段约定提供绝对路径。[调试依赖自动准备](#调试依赖自动准备)

| 对象 | 必需内容与边界 |
|---|---|
| model | name（实际 served model name）、root（宿主资产根）、runtime_root（载体资产根）、files（相对路径→SHA256）、weight_files（全部权重文件）、config（原始配置相对路径）。全部权重及 index、config 必须固定内容，不改架构名 |
| runtime | kind=docker/process、python（实际解释器）、versions（安装包名→准确版本）、files（载体源码绝对路径→SHA256）、env（非凭据环境）；可选 cwd。源文件清单至少包含注册检查所用 implementation 和 registry |
| service | ownership=owned/borrowed、endpoint（执行主机有效 IP/localhost 及显式端口，运行时核对本地归属）、retention=keep/stop、timeout_seconds（1–3600）、weight_markers（实际日志中的真实权重加载标记） |
| 新建服务 | service.command 为明确 argv。process 在目标解释器环境启动独立进程组；docker 创建 host network 载体，先复验再执行命令并保存日志。须显式model路径、served model name、host和port，前三者分别绑定runtime_root、name和端点端口；支持--model与vllm serve位置参数。不添加 trust_remote_code、量化、graph 等隐式能力 |
| service.docker | owned Docker 必需 image_id=sha256:完整ID、name、devices（显式/dev路径）、mounts（source/target/read_only）、memory、shm_size、cpus。只读挂载模型及必需驱动；不要默认传入全部卡。计算节点/dev/davinciN与声明的物理编号必须一致，不接受节点重映射 |
| 复用服务 | service.identity：Docker 使用完整 container_id、image_id、started_at；process 使用 pid、start_ticks、pgid。process 另提供 log_path，Docker 可选 log_path，否则读取容器日志。borrowed 的 retention 只能 keep |
| registration | resources 指向完整总 Skill 根或其直属 skills 目录，也兼容已有平铺资源根（含 vllm-model-register/scripts/check.py）；嵌套布局从所给副本的 references/skill-layout.json 定位入口，按总入口静态资源规则枚举并记录实际身份，复制前后核对源、目标的集合和摘要，不读取构建清单。平铺目录继续支持普通文件，排除缓存、日志和维护项，拒绝链接及特殊文件。request 指向目标载体的公开 check 请求。核对原始 architecture、运行 config 路径及 implementation/registry 内容身份，复制资源而不挂载开发 SDK，执行公开 check.py 并核对本次 JSON 回执 |
| npu | devices 为唯一的宿主物理卡编号数组；可选 allocation={path,sha256} 绑定 completed allocate 回执。仅校验后的共享回执允许同卡其他任务；无回执保持独占。本载体越界用卡始终阻塞。最终载体实测物理→逻辑→进程索引，核对集合与顺序，详见下节 |
| required_features | 必需 text/chat/stream/image，用 required=true 的用例覆盖；image 至少两个内容不同的内嵌图片用例 |
| cases | id、kind、route、payload、semantic、required；可选 min_prompt_tokens、expected_prompt_tokens。text 对应 /v1/completions；其他为 /v1/chat/completions。payload.model 必须匹配 name，n=1；stream 为布尔值。图片用 data:image/png/jpeg/webp;base64 URI 固定内容 |
| semantic | `exact` 和 `exact_or_review` 要求 `expected` 是非空字符串数组，每项须有非空白内容。协议通过后去掉回答首尾空白，全文匹配任一预设答案即为 `pass`。未命中时，`exact` 返回 `fail`，`exact_or_review` 返回 `review_required`。`review` 始终要求 Agent 阅读原问题和完整回答后复核。 |
| build | 仅 owned Docker：context、files（整个context全部文件SHA256）、dockerfile（清单内相对路径）；可选 builder=default/legacy，仅显式legacy才对该命令设置DOCKER_BUILDKIT=0，不修改全局环境或失败后自动切换。校验后一次构建，使用实际 --iidfile 结果覆盖无build时的image_id输入，不依赖可变tag。SDK/适配源码及原Dockerfile的构建选择由授权运行输入明确提供 |
| handoffs | 可选 prepare/model/image/precheck/adaptation/registration→{path,sha256}，核对对应 task_id 及完整 1.0 completed 共同外层；precheck 另核对原始 config、目标版本声明、资料结论及允许路线，并保留来源；registration_required/adaptation_required 的静态 support=review_required 仅在对应 completed/pass 注册/适配交接齐备时允许，其他失败或待复核结论仍阻塞；不能代替当前资产/载体/注册/NPU/请求核验。原始支持度/适配允许范围仍须按Skill步骤核对 |
| api_key_env | 可选目标执行环境已有 API key 环境变量名，认证值只在请求时读取；不得将 token/password/API key 写入 env、argv 或报告 |

--plan 只检查请求形状和输出边界；不验证资产是否存在或支持情况，不写目录、不安装、不构建、不启动。运行目录为 work-root/run-id/verify-agent/独立attempt；不得位于技能、资产或构建context内，不覆盖旧尝试。

`target.vllm` 是预检目标声明。`runtime.versions.vllm` 取自实际部署载体的安装包，保留完整版本（如 `0.30.0+empty`）。两项均须为非空字符串，两者不同可继续部署。最终载体探针逐项核对 `runtime.versions` 中的完整版本以及源码和模型文件摘要，部署交接将核实后的运行环境传给精度和导出阶段。

所有操作均保护完整总 Skill 根，包括嵌套 Skill 及共同契约，不依赖插件标记。verify的计划根据显式请求核对模型/注册资源/构建根；review、stop及inspect-devices的计划不读取来源交接，实际操作读取并绑定来源后核对已声明的保护根。路径无效不得执行停止效果。

## 调试依赖自动准备

自有 Docker 和 Linux process 部署在目标运行环境核验后、启动模型前检查两个分发包。普通部署也执行。每个包单独持锁复查，缺失时调用服务的 `runtime.python` 安装，在新 Python 进程中导入相应接口。borrowed 服务只做只读检查。`--plan` 的 `debug_tools` 显示解释器、来源、缺包时使用的版本和操作。

| 分发包 | 在线准备和选择规则 |
|---|---|
| `mindstudio-probe`（导入名 `msprobe`） | 缺包时默认从 PyPI 下载 26.0.0 的兼容 wheel，并按发布元数据校验 SHA256。有 `worker_capture.expected_msprobe_version` 时使用该准确版本。已安装且接口可用时复用；未指定准确版本时保留已有可用版本。 |
| ACLGraph 原生张量所需的 msProbe | 原生图请求缺包时，在线从上游固定提交 `7ae8857f16ced36aca1a7138de21c09a4c6e9925` 用目标 Python 构建 26.0.0 的 `aclgraph_dump` wheel。需要镜像已有匹配的 TorchNPU、Git、uv 和上游编译工具链。安装前核对扩展文件，安装后复验 `AclGraphDumper`、`acl_tensor_save` 和原生扩展。显式指定其他版本时可提供对应扩展 wheel。 |
| `mindie-debugger`（导入名 `mindie_debugger`） | 缺包时下载上游 GitHub Release 0.1.4 的固定摘要 wheel，要求目标 Python 3.11+。检查 `MemoryWatchpoint.watch/check`；请求图缓存时还检查 `ACLGraphAddressTracker`。 |

网络获取和原生构建只在缺包且选择在线模式时执行。目标 pip 需要支持 `install --dry-run --report`。安装器解析二进制依赖，核验下载摘要，再安装缺项。已有版本冲突、导入损坏、依赖解析要求替换已装软件或缺少编译条件时，记录该包的失败原因。单包失败后继续处理另一个包和普通功能验证，各诊断按实际所需接口判断。容器可写层中的安装随该容器保留，新建容器会重新检查。

**完全离线。** 在 verify 请求顶层或客户 Agent context 中提供 `"debug_tool_install": {"wheelhouse": "/data/debug-wheels"}`。这个路径是部署主机上的专用绝对目录。放入两个工具及缺失依赖的兼容 wheel；原生 ACLGraph 需要匹配目标 Python、TorchNPU 和平台的扩展 wheel。核对制品来源后在目录内生成 `SHA256SUMS`，每行格式为 SHA256、两个空格、wheel 文件名。Docker 自动只读挂载。缺少文件、摘要错误、离线依赖不完整时，回执记录缺项。

**现场验收。** 在待验收机器上使用实际部署请求，只在测试用自有环境中执行。以下变量为该机的实际绝对路径。

```bash
python3 "$VERIFY/scripts/verify.py" --request "$REQUEST" --work-root "$WORK" --run-id debug-tools --plan
python3 "$VERIFY/scripts/verify.py" --request "$REQUEST" --work-root "$WORK" --run-id debug-tools
```

打开返回的部署报告，按 `detailed_report.debug_tools.receipt.path` 定位同次尝试的 `debug-tool-preparation.json`。每个包分别记录 `installed`、`reused` 或 `failed`，以及可取得的安装前后版本、目标解释器和运行时版本。安装记录含制品来源与 SHA256。用同一保留环境再次检查应为 `reused`。原生图、缓存快照和 Attention KV 重放的实机结果以对应采集回执为准。

## msProbe 采集准备

使用[采集请求示例](../assets/worker-capture.request.example.json)在 verify 输入中声明可选的 `worker_capture`。Eager 服务使用 `adapter="msprobe_pytorch_eager"`。单机图服务使用 `adapter="msprobe_pytorch_aclgraph"`，逐请求与各 rank 的适配范围见[图重放契约](runtime-capture.md#按实际-http-响应查询图重放)。两种适配器均须声明宿主绝对路径 `output_root`，可选 `expected_msprobe_version` 精确匹配目标解释器安装的 `mindstudio-probe` 分发包版本。未知字段、非法类型和相对路径按输入无效处理。普通部署可省略整个对象。可选 `decode_cache={"max_snapshot_bytes":16777216}` 设置一次前向内所有快照共用的字节预算。全层观察使用 `layer_scope=all`（默认）。单卡 Eager 的旧式单步观察可选 `legacy_pair`，ACLGraph 的缓存观察要求 `all`。完整模型应按实际数据量设置预算。迁移阶段照常引用该请求文件及其 SHA256，公开的 `--plan` 只检查请求形状。

采集服务须为自有。Eager 适配器要求显式 `--enforce-eager`，支持单 NPU 或单机多 NPU 纯张量并行，TP 大小须等于选定物理卡数。ACLGraph 适配器支持单卡或单机纯 TP 的同步文本服务。非量化图服务使用 BF16，量化图服务按[量化部署验收](../../../references/quantized-deployment.md)核对声明和实际计算 dtype，要求单活动请求、冷前缀。启动时通过 `--compilation-config` 指定 `FULL` 或 `PIECEWISE`，省略 `--enforce-eager`。图模式的全层缓存快照限单卡。按声明及目标环境核对并行设置。已有 `--additional-config` 指定的 `dump_config_path` 或目标环境的 `MSPROBE_CONFIG_PATH` 会产生配置冲突。Docker 请求须在创建容器前显式声明可写 bind mount；`output_root` 可为挂载源或其子目录，覆盖本次尝试的映射须唯一、未被其他目标挂载遮蔽。Linux process 使用同一宿主路径。输出根须在 Skill、注册资源、模型和构建输入之外。

注册复验后、模型启动前，在 `output_root/<attempt_id>/msprobe.json` 生成 PyTorch 配置。Eager 的 `dump_path` 指向载体视角的本次 `dump/`，ACLGraph 指向 `dump/native/`。Eager 配置保存模块和受支持 API 的前向输入输出（`task=tensor`、`level=mix`、`risk_level=ALL`、`tensor.data_mode=["forward"]`），初始 `dump_enable=false`。短探针使用目标 Python、有效环境和载体身份，导入 PyTorch 调试入口，调用目标版本的配置解析器并核对结果。探针将唯一校验内容写入预定输出目录，宿主读回一致后移除校验文件。准备阶段封存配置和适配器源码摘要。服务启动时加载适配器；模型、Eager、并行和调度参数沿用原请求。

每次声明采集的 verify 尝试在其证据目录生成 `worker-capture-preparation.json`。其中有 `run_id`、`attempt_id`、适配器、目标解释器；随进度记录实际版本、`config={path,runtime_path,sha256}`、`dump={path,runtime_path}`、探针观察及读写结果。宿主消费者用 `path`，worker 用 `runtime_path`。结果见 `verification-manifest.json` 的 `detailed_report.worker_capture={status,reason,receipt:{path,sha256}}`，不参与普通功能成功判定。已完成最后一次 worker 身份复核的部署交接也包含该字段，和 `final_service` 一起写入后再计算交接摘要。

准备成功时，回执的 `adapter_files["bootstrap.py"]` 记录本次启动脚本的 SHA256。`config.runtime_path` 的同级 `adapters/` 是服务进程使用的脚本目录。客户交付可凭归档的回执解释监听进程快照中的包装 argv，见[三文件交付的进程快照核对](../../../../../references/tuning-handoff.md#cann-的两种证据来源)。

| status | 可依据的证据 |
|---|---|
| `prepared` | 目标解释器解析了初始关闭的配置，宿主确认载体可写入指定目录。复用在线服务前同时核对最终部署成功及 `final_service.state=retained`。worker 挂接与正式采集另行验收。 |
| `unavailable` | 采集准备不适用或执行失败。按 reason 排查模式、包、配置、挂载或读写问题，服务继续原部署流程。 |
| `not_attempted` | 前置部署步骤失败，报告保留阻塞原因。 |

复核顺序为最终验证报告中的 `handoff_sha256` → 部署交接中 `worker_capture.receipt` 的路径与 SHA256 → 准备回执中 `config` 的宿主路径与 SHA256。服务停止、配置改变或 worker 身份变化后，回执仍描述原尝试的准备结果。取消和最终证据写入失败按 verify 原有失败规则处置。

## 设备编号与有效运行环境

共享分配的算法、5%预留和容量不足用户决策见[共享部署契约](../../../../../references/customer-observations.md#空闲优先与共享部署)。allocation 在 --plan 中只检查引用形状；执行时验证摘要、观察、配方、逐卡预算、选卡和 argv 一致性。创建载体前及启动模型前分别观察最新容量，不改变已确定比例。原全空闲方案出现外部进程须重新规划；驱动或容器共享失败保持原诊断。运行后复核及导出只核验分配证据和服务归属，不把已加载权重后的剩余显存再用作启动门槛。

支持单机 Linux 上已识别的 Ascend 910B 整卡和 Atlas A3 双 Chip 布局。A3 依据 npu-smi 的 Chip Phy-ID 绑定物理设备，分别保留板卡号、Chip、宿主机逻辑 ID 和容器可见编号。其他型号、虚拟设备或未知布局阻塞。Docker 必须通过当前执行主机的本机 Unix socket 访问；控制入口在服务器宿主侧读取 /proc 与 npu-smi。不能在 macOS 或隔离的 PID 命名空间中用本机观察冒充服务器证据。

解析映射表时去除 Chip Name 字段两端的格式空白，再判断 MCU 跳过项和计算芯片型号；空格、制表符及 LF/CRLF 换行不改变映射结果。未知型号、非法计算 Chip/逻辑编号、重复映射仍阻断，不通过忽略异常行继续部署。

- owned Docker 创建时 ASCEND_VISIBLE_DEVICES 选择物理卡；省略则由 npu.devices 生成，显式值必须选择同一物理集合。仍只传选定 /dev/davinciN 和已声明管理节点，不扩大设备或权限。
- 独立探针在最终载体、目标 Python 中加载 libascendcl.so。基础探针仅在自身环境中移除 ASCEND_RT_VISIBLE_DEVICES，使用 aclrtGetLogicDevIdByUserDevId、aclrtGetPhyDevIdByLogicDevId、aclrtGetLogicDevIdByPhyDevId 查询并双向核对。记录返回码、实际库路径/摘要、AscendCL API版本、解释器和环境；不设置设备或分配设备内存。
- owned 服务未显式提供 RT 时按选定物理卡顺序生成逻辑编号；已有 RT 按逻辑号验证并保留顺序，冲突阻断。第二个探针在最终有效环境下验证进程索引。短任务和模型启动均显式注入相同环境；不靠 Docker 客户端自身的环境传递。
- borrowed 服务只读取实际 API 进程的声明环境键和设备键，不改写服务环境；若实际未设置 RT，不补写一个虚构的启动值。容器基础可见范围可大于本次选择，进程实际可见及本载体实际用卡集合仍须与选卡一致。
- 所有宿主计算进程均参与归属检查，保留 NPU ID 和 Chip ID，使用完整CID/cgroup或PID/starttime/进程组核验。每张选中卡必须有本载体worker；独占方案拒绝同卡外部任务，校验后的共享方案将外部进程单列，不纳入服务身份签名或清理对象。外部进程正常变化不单独使共享复核失败。本载体不得越界用卡，worker加载的CANN库须与探针对应。真实功能前后及观察结束时仍复核本服务PID/启动身份。

原请求及 handoff.runtime 保持声明内容。attempt内保存 declared-request.json；不可变设备观察目录保存 device-mapping.json、effective-runtime.json及基础/最终探针。handoff新增 declared_request、device_mapping、effective_runtime 三个 {path,sha256} 引用。映射绑定原请求、宿主hostname/boot_id、完整资源与启动身份、选中物理卡、三类编号、CANN库及解释器；有效环境只允许按映射补全设备变量。公共静态校验归总Skill的 scripts/device_contract.py，消费者不得私自重写原请求。

接口依据：[物理→逻辑](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_2059.html)、[逻辑→物理](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_2060.html)、[进程索引→逻辑](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_2057.html)。文档支持不等于目标镜像已通过实测；实际缺失接口或非零返回码阻断，保留原始诊断。

## inspect-devices 只读复核

请求为 {handoff:{path,sha256}}，指向新的 deployment-handoff.json。--plan 只检查形状。实际运行校验完整证据链、宿主与载体身份，扫描全部物理卡的计算进程，重新探测最终环境映射并比较PID/starttime；输出独立 verification-manifest.json，operation=inspect-devices、conclusions.devices=pass 才算通过。旧交接缺映射时 blocked/退出3，要求重新执行verify取得证据，不能凭旧设备数量补齐。接口缺失、映射变化或归属错误保留失败回执；取消为failed。

本动作不复跑功能、注册或精度，不启停模型，不改写旧交接；owned和borrowed都只读处理。精度任务通过此公开CLI在评测前后复核。快照证明观察窗口内的实际使用，不能表述为服务永久不会变化；容器重建、宿主重启或库身份变化后须重新验证。

## 功能及生命周期

先核对资产，再纳入载体并核对版本/逐文件内容/原生NPU，再调用注册公开检查，随后启动或核验服务。readiness 核对唯一served model name和model card的实际root，必须绑定到固定资产根；进入功能前还须匹配监听socket、实际API/worker解释器和NPU PID/cgroup，读取真实加载日志。HTTP非200、错误model、空生成、多choice、不完整finish_reason、SSE错误/截断/结束后数据均不能通过。单用例失败不跳过其他独立用例。

共同结果含 inputs、status、conclusions、evidence、uncovered，兼容旧 success/summary/detailed_report/report_path。执行 completed 只代表测量结束，success 仍要求每项必需结论 pass；语义 review_required 时 success=false，退出1。blocked 退出3，输入无效退出2，执行/证据失败退出1。每次结果保留原始请求、HTTP/SSE、组装文本、逐项结果和精确资源身份。正式精度与性能不写成通过。

JSON与SSE共用usage校验：可省略或为null，提供时必须为对象；已提供的prompt_tokens、completion_tokens、total_tokens须为非负整数，布尔值不能冒充计数。SSE保留最后一个非null且经校验的usage；min_prompt_tokens须为非负整数，声明正门槛时必须由实际prompt_tokens满足。expected_prompt_tokens为可选正整数，声明时要求实际usage.prompt_tokens完全相等，用于发现原生模板观察与服务分词不一致；缺失usage也拒绝。无效usage只使该用例失败，保存原始响应及错误，继续其他独立用例。测量失败时仍按明确的资源策略交接，不将completed或keep解释为功能通过。

owned 服务失败或取消只处理已核对的自有资源；成功默认 keep，临时 stop 策略明确记录。borrowed 始终保留。创建过程取消会按创建意图的唯一 owner nonce、image、完整CID及名称进行一致核验；不以名称单独证明归属。停止不删除镜像、容器或运行证据。SIGTERM/SIGINT视为取消；目标短任务使用Linux subreaper收养派生进程，按PID/starttime取消自有任务树，再结束Docker客户端；独立SDK子进程创建新session也不能绕过任务回收。

最终清理或独立stop期间取消，记录原始取消诊断，在暂缓后续SIGINT/SIGTERM的区间只恢复一次精确身份清理；沿用已有停止/命令时限，不无限重试。恢复失败明确记录cleanup_error，不能假称释放；borrowed只重核交接。被取消操作始终failed且success=false，即使清理已确认，lifecycle也仅描述资源结果。终态写入期间收到取消也归档failed，并恢复原信号处理器。服务最终状态、取消、恢复错误及暂缓信号分别保留。

### Docker 服务就绪前的退出

新建的自有 Docker 服务在本次容器中记录启动监控进程的 PID、Linux 启动时间和本次身份。就绪循环在请求 `/v1/models` 前核对容器与启动状态。首次监控记录最多等待 10 秒，并受 `service.timeout_seconds` 剩余时间约束。记录建立后，服务可在请求的就绪预算内加载权重和初始化引擎。等待期间，命令提前退出（包括退出码 0）、被信号终止或无法执行都会结束本次启动。监控进程消失且无最终状态时，回执明确标记退出码未知。

启动失败时，`verification-manifest.json` 的 `diagnostic` 和返回结果的 `detailed_report.ledger` 中的 `service` 步骤保留失败原因。`diagnostic.service_startup` 包含状态，以及适用的 `exit_code` 或 `signal`。取证成功时，`log_path` 指向本次尝试的 `failure-service.log`，`log_tail` 提供经过脱敏的末尾最多 12 行、2048 个字符。取日志失败时，原始退出诊断和 `detailed_report.log_capture_error` 分别保留。记录完成后按现有归属规则清理自有容器。进程持续存活且服务在整个预算内未就绪时，返回原有的就绪超时。

## review 和 stop 输入

--action review 的请求为 {source:{path,sha256},cases:{用例id:{verdict:pass/fail,reason:中文理由,response_sha256:摘要}}}。source 必须是本次 verify completed、除 semantic 外全部必需结论 pass 的不可变报告；原报告须具备七项基础结论，声明量化时须通过 `quantization` 并核对量化证据摘要，声明 ACLGraph 采集时另须 `graph_execution=pass`，原请求与结果的必需用例须一一对应且协议通过；全部必需响应、原始cases清单与绑定SHA256的部署交接证据必须完整。只完整复核所有必需且待复核用例。复核时重新校验响应与原HTTP/SSE摘要，生成新报告，原报告不变。该操作不刷新运行态，不重复启停服务。

--action stop 的请求为 {handoff:{path,sha256}}，指向 deployment-handoff.json。仅接受 owned，复查完整资源及启动身份，Docker 还须 owner nonce 匹配；PID/CID或启动身份变化则拒绝。stop 只对 lifecycle 给出结果，不宣称重新验证了功能。停止后的证明保留为独立结果。

process长期服务的主PID已退出而原组号仍有成员时，不能以成员启动时间较晚推断归属；拒绝发信号并报告清理未完成，保留诊断供授权人工核对。组内没有成员时直接记录已停止，不再向旧组号发信号。短检查任务另由仍存活的subreaper管理，不依赖此推断。

多机、bridge network、非Linux进程归属和容器外调度未实现。历史精度目录的启动脚本不属于本次新链，不能调用它们建立第二个生命周期所有者；其精度入口迁移留待对应Skill范围。


## Eager 单请求采集与回查

在最终执行主机上调用同一个 `scripts/verify.py`。对 `--action capture-one`，请求示例如下。

```json
{
  "source": {"path": "/work/run/verify-agent/attempt/verification-manifest.json", "sha256": "<报告的 SHA256>"},
  "request_id": "sample-001",
  "prompt": "1, 2, 3,",
  "max_tokens": 2,
  "output_index": 1
}
```

入口沿报告、最终交接和准备回执校验配置，要求自有且 retained 的单 rank NPU 服务。实际 runner 须为同步 Eager，服务由 Python 模块入口或 `vllm serve` 启动。未匹配的运行源码、缺少进程就绪记录、提前 EOS、混入其他样本及未覆盖的解码层会留下失败原因。首次执行包含一次关闭采集的同参数对照请求。可选 `allowed_token_ids` 对两次请求采用同一选词限制，并核验指定输出的分数确有变化。

全部文本解码层由实际模型和配置层数共同确定。每次前向记录实际输入行、位置、logits 行、msProbe step 和 rank。每个产生输出的前向保存独立的全词表 logits 与 greedy 选词分数。非空张量校验原始文件；msProbe 对零元素结果只记录 shape 和 dtype。索引保留 msProbe 支持且实际调用的模块/API、父调用、参数位置、dtype、shape、原生张量文件及 SHA256；文本请求不会经过视觉编码器。`capture-receipt.json` 给出离线回查入口，部署交接保留原摘要。

`--action capture-read` 使用采集回执作为 `source`，再提供 `request_id` 和零基 `output_index`。返回实际前文、两份完整向量、候选和已接受 ID 以及同次前向的张量引用。默认返回所有调用；可用 `layer`、`api`（如 `Functional.linear`）和层内零基 `occurrence` 选取一次调用。非有限分数在 JSON 向量中以字符串表示。使用 `torch.load(path, map_location="cpu", weights_only=True)` 打开 msProbe 的 .pt 张量。两种操作沿用 `--request`、`--run-id`、`--work-root` 和静态 `--plan`。

全程回执也可选择 `view="timeline"`、`forward_id` 或零基 `prompt_position`，与 `output_index` 互斥。时间线给出半开位置区间及可空的输出序号，前向和位置查询沿用层及快照选择条件。见[完整请求回查](runtime-capture.md#从完整请求回查每次前向)。

针对已采集缓存的前向，查询还返回 `decode_cache`。可选字符串 `cache_snapshot` 使用具体快照名，例如 `ssm.after`，返回该张量完整的 `values` 和 `shape`。可用零基 layer_index 或完整 layer 路径定位实际层。全层模式另支持 input、output 激活快照；普通注意力和 GDN 的快照名见[单步缓存查询](runtime-capture.md#从一次-decode-回查层缓存)。单卡 Eager 的压缩 KV 和 RoPE 写后值分别使用 `mla.latent.after` 和 `mla.rope.after`。[MLA 缓存字段](runtime-capture.md#单卡同步-eager-的-mla-缓存)

## 正式评测采集会话

客户同步 Eager 定向部署优先使用与最终镜像及解释器匹配的 CLI 观察。缺少观察时，`worker_capture.probe_sync_scheduling=true` 让最终载体运行原生 API server 的 CLI 探针。支持关闭异步时，采集包装命令显式加入 `--no-async-scheduling`。准备回执 `sync_switch.status` 记录 supported、unsupported 或 unknown。后两种情况保留部署参数，由在线检查判断实际调度。

`verify.py --action capture-session` 沿用 request/work-root/run-id/plan。Token 定向重跑先提交 `{"operation":"check","profile":"token_prediction","source":{"path":"部署报告绝对路径","sha256":"报告摘要"}}`。该操作核验引擎和每个预期 rank 的进程身份与实际调度，成功返回 `engine` 和 `workers`，失败返回 blocked 及具体原因。检查期间不创建会话租约。引擎和所有 rank 的异步调度标志须与采集策略一致。默认值为 `false`，受控混批选用 `async` 时须为 `true`。旧部署缺少回执时须重新部署后才能开始新的 Token 采集。每题 arm 再次核验。历史结果可继续离线读取。

Qwen3-14B 的定点重放使用 `check` 的 `attention_replay` profile，复用调度和进程身份核验，并核对 worker 的 L0、MindIE 导入和 40 层写挂点回执。缺少专项能力时返回 `blocked`。[运行时采集契约](runtime-capture.md)

begin 请求字段为 operation=begin、source 部署报告摘要引用、owner_pid；返回不可变 session 引用，租约绑定 PID/启动身份、部署、派生配置和 nonce。客户受控混批用 `operation="batch-trace"`、部署报告 `source` 和实际 `response_id` 查询 `batch_trace`。该回执记录各 rank 的有效行、成员进出及提交时的在途前向。[批次回执与验收](../../../../../references/continuous-batching.md)

`arm`、`seal`、`end` 和 `status` 的 `source` 为 session 引用。单请求 arm 在顶层填写 sample_key/native_id/trace_id，可选正整数 cache_output_index 或 `cache_capture={"mode":"full_request","max_request_snapshot_bytes":正整数}`。后者要求部署使用全层缓存观察；seal 必填 trace_id 与 http.request/http.response 原始字节文件 `{path,sha256}`；end/status 无其他字段。--plan 仅校验形状，零目标环境访问和写入。

begin 核验自有 retained 服务、新适配器真实 worker/engine/frontend 就绪记录与摘要；prepared 不等于 ready。跨命令通过文件锁保护持久 lease 状态，不依赖上次命令持有的进程锁。旧 capture-one 在租约存在时也拒绝。重复 arm、已封存 trace、其他控制者或失活租约不覆盖现场。

单卡 Eager（同步或显式 `--async-scheduling`）的 `profile="batch_joint"` 在成员回执中增加原生张量切片、logits 和可选的全层缓存状态。`profile="batch_identity"` 只记录真实前向、Token 行和接受结果。两种批次模式都在 arm 的 `requests[]` 中一次登记至少两个成员，每项包含 `sample_key`、`native_id` 和组内唯一的 `trace_id`。随后按成员分别 seal。见[批次身份协议](runtime-capture.md#查询同一次前向中的多个请求)。

单卡或单机纯 TP 的 Eager、FULL 或 PIECEWISE 文本服务在 arm 时可选 `profile="token_prediction"`，按样本导出完整词表预测回执。参数、实际 HTTP 字节约束和可迁移文件布局见[单题预测协议](runtime-capture.md#仅采集单题的-token-预测)。

前端从实际 engine_client.generate 参数取得 external ID，经 InputProcessor 记录 engine internal ID，并记录完整响应 ID 与最终引擎 Token 序列；不会将 Chat 请求套成固定 cmpl 后缀。worker 前向覆盖模型执行至 compute_logits；关闭 debugger 后复制原始全词表 logits，argmax 前复制处理后分数，调度器输出为最终接受依据。每个已开启前向都有 begin/end。seal 核对正式响应、接受序列、前文、所有 Token 前向、实际模块/API 调用与文件后生成 capture-receipt。EOS 短输出允许封存，不伪造第二个 Token。

单请求文本 greedy 会话支持同步 Eager 和单机纯 TP 的 ACLGraph，图服务可按响应回查各 rank 的实际重放。单机多卡同步 Eager 会话按实际 TP 组采集单图、SSE 和显式 seed 的随机采样证据。双卡已按场景做过实测，四卡和八卡的这些生成场景仍待实机验证。[单机图重放](runtime-capture.md#按实际-http-响应查询图重放) · [生成场景与双卡实测范围](runtime-capture.md#双卡图文流式与固定-seed-采样)

msProbe 的覆盖范围为实际模块与注册 API；不保证设备 kernel 内部或未注册扩展内部可见。采集协议 2 校验部署的 hook 包摘要、实际加载的方法、会话绑定的来源和运行事件。采集失败不更改普通部署生命周期结论；会话操作自身失败返回 1，输入错误 2，成功 0。end 仅释放本次会话，未完结实际请求保留租约；不停止模型或其他任务。采集回执与查询产物独立于部署交接，后者不回写。

同步 Eager 的单机多卡全程采集使用 `capture-session`。封存回执包含一次逻辑前向及所有参与卡的本地逐层原值索引。按输出或 prompt 位置读取时可指定 `rank`。设备、分片及快照预算的语义见[运行时采集](runtime-capture.md#单机张量并行联合采集)。

## NPU/CPU 首差的模块与 API 采集

在 retained 的 FULL 或 PIECEWISE 服务上，首差定位使用捕图前布置的观察点，见[原图 L0/L1 契约](../../../../vllm-precision-align/references/tensor.md#full-与-piecewise-的目标步诊断)。以下为同步 Eager 的 msProbe 窗口采集流程。

在已加载本版 Eager 适配器的服务上，精度任务使用单题 `capture-session` 租约与 `profile="tensor_alignment"`。若 `tensor_plan` 的格式为 `npu-cpu-worker-plan-v1`，worker 会在冻结前文、目标位置和输出行一致时打开 msProbe 窗口。配置沿用已核对的同步 `tensor` / `mix`，L0 与 L1 表示从该窗口选择的模块或 API 边界。普通 `tensor-plan-v1` 继续按清单采集指定槽位。

单卡 BF16 Qwen3 的目标前向另记录根调用 `@root`、动态父调用序号和子模块角色。每层注意力从当前 worker 的前向上下文核验实际模块、页表、有效位置和本次写入槽，按逻辑顺序保存当前步之前的 K/V。logits 处理器的模块型实参绑定到本模型的独立 LM head 权重。参数及缓冲区按内容、精度和形状复用同一次采集中的文件。证据缺失的调用会列出原因。[CPU 重算覆盖范围](../../../../vllm-precision-align/skills/vllm-precision-compare/references/tensor.md#qwen3-14b-的模块级-cpu-重算)

L0 按实际进入顺序记录每个模块的路径、rank、调用序号、输入参数、输出以及进入时的参数和缓冲区。实物保留原始 dtype 和形状，相同实参提供可跨重放复核的值摘要。L1 单独重放，只将 L0 比较回执列出的失败调用及其内部注册 API 送入原生数据收集器，并再次核对该次调用的输入摘要。每份 `dump.json` 和相邻的 `dump_tensor_data/` 都绑定到原生调用树和当前 worker 的文件。无法封存的操作数、未识别的模块和未注册的融合计算在报告中保留为待定位项。

服务侧回执提供 `tensor_bundle` 和 `receipt` 两个摘要引用。前者指向 `npu-cpu-worker-capture-v1`，后者绑定租约、样本、原始 HTTP 字节、部署和采集计划。单机纯 TP 的每个模块调用保留实际 rank，输出 rank 的原始 logits、处理后概率和已接受 Token 用于核验同端复现。完整用户入口及输出字段见[精度阶段契约](../../../../vllm-precision-align/skills/verify-agent-plus/references/contract.md#npu-cpu-首差定向重放)。

`capture-session` 接受只读操作 `graph-trace`，以部署报告和真实 HTTP 响应 ID 读取单机纯 TP 各 rank 的实际 FULL 或 PIECEWISE 轨迹。相同模式下 `token_prediction` 接受逐请求 arm/seal。输入、回执字段和回退时的状态见[图重放查询契约](runtime-capture.md#按实际-http-响应查询图重放)。
