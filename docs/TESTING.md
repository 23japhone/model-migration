# 验证与证据

以下命令从仓库根执行，控制解释器为 `python3`（要求 3.10+；本次观察为 3.12.12）。`-B` 避免写入源码字节码缓存。每块命令独立执行并记录结果，不能因上一块失败漏掉无依赖检查。不安装缺失工具，不把文档检查扩大为下载、服务启动或 NPU 任务。

## 当前验证基准

### 连续批处理的三层精度对齐

在仓库根分别运行以下离线回归。第一组覆盖同步与异步参数传递、原生逐题计分与重试、非零成员行、TP 布局缺项及乱序回收。第二组从搬运后的 GPU 包重读真实文件，包括无输出的 prefill 块及接受步的全词表文件。

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_continuous*.py' -v
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_native_token_import.py' -v
```

实机分别记录共享前向、成员进出和提交重叠。执行三层验收时保留每个配置的原件、数值结果及未覆盖原因。[实机配置矩阵与逐层判据](../skills/vllm-model-migration/references/continuous-batching.md)

### 通用逐题精度对齐

2026-12-09，逐题精度改动 `bf1f734` 完成离线验证并合入本地 `dev`（`f1dd259`）。执行 `python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -v`，共 1420 项，1415 项通过，5 项因本机缺少可选 msProbe 或 MindIE Debugger 跳过。结构审计为 0 错误、640 条软提示，25 个公开入口的 `--help` 检查通过。

公开链路用例复核 200 道题的原生回执，确认等分时仍记录双向翻转，按逐题阈值判定并将四道差异题交给 Token 阶段。其他用例覆盖多子集重号、冻结数据和选样摘要、零及部分配对、连续指标、缺整份数据集回执、待复核场景的重放和续接，以及改善题从有效 Token 首差进入张量诊断。设备上的原生采集和复测需单独验收。 [逐题判定与回执契约](../skills/vllm-model-migration/references/task-quality.md)

### 输出异常预筛与自动定界

2026-12-09，功能提交 `676e17e` 合入本地 `dev`（`c8fb943`）。Python 3.12.12 执行 `python3 -B -m unittest discover -s tests/vllm-model-migration -q`，共 1412 项，1407 项通过、5 项跳过。结构审计为 0 个错误、632 条软提示。公开入口与搬迁专项 18 项通过。

[诊断和定界专项](#普通精度评测与三步定界的独立汇总)分别通过 39 项和 41 项。离线用例覆盖正常结构化输出、重复与控制字符异常、HTTP 响应乱序时的题号关联、原始生成复现、重放预算耗尽和旧回执只读复筛。目标机上用新版重新检查 GSM8K 200 题的命中数与客户 `--task` 后处理耗时仍待验收。[输出异常预筛契约](../skills/vllm-model-migration/skills/vllm-precision-align/skills/verify-agent-plus/references/contract.md#输出异常预筛和只读复筛) · [定界与预算契约](../skills/vllm-model-migration/skills/vllm-precision-align/references/contract.md)

### 缺省 GSM8K 内置配方

2026-12-08，功能提交 `e322ee1` 合入本地 `dev`（`859a0d0`）。数据集与正式 catalog 绑定专项共 51 项通过。回归覆盖首次选用内置配方、完成后复用准备回执、下载失败后显式续接，以及显式 `preparation` 和 `default_local` 的优先级。测试替换 HTTPS 响应和 EvalScope 原生 catalog 调用，实际执行数据落盘、解压和准备回执核验。目标机真实下载及原生评测仍待验收。[客户数据准备契约](../skills/vllm-model-migration/references/customer-observations.md#原生数据集目录)

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/evaluation -t tests/vllm-model-migration -p 'test_dataset*.py' -q
python3.12 -B -m unittest discover -s tests/vllm-model-migration/evaluation -t tests/vllm-model-migration -p 'test_prepared_catalog.py' -q
```

缺省 GSM8K 配方合入时，运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -q`，1394 项通过、5 项跳过。结构审计 0 个错误、626 条软提示。

### 独立 EvalScope 容器

2026-12-08，在 Linux/arm64 Atlas A2 上，以全新宿主机控制 venv 运行客户准备与公开评测入口。该 venv 以 --without-pip 创建，隔离系统和用户包目录。运行前后分别检查，EvalScope、Transformers、PyTorch 三个模块均不可见。机器上的其他 Python 环境保留原状。评测镜像以 Python 3.12 为底，基础镜像预置按 PyTorch 官方 SHA256 核过的 ARM64 CPU wheel，原版安装器在镜像内安装 EvalScope 1.15.1。

| 验证项 | 现场证据 |
| --- | --- |
| 部署前数据和 tokenizer | Qwen3-4B 的 GSM8K 预检返回 1 条样本、92 个输入 token，功能模板渲染完成。NPU 4 的驱动报告设备已被其他容器占用。 |
| 复用服务的正式评测 | 复核现有 Qwen2.5-7B-Instruct 的部署回执与当前容器身份后，重新做数据和 tokenizer 预检。GSM8K 输入为 109 tokens，功能提示为 43 tokens。通过公开部署加精度入口，实际 HTTP 响应、原生报告和结果回执均覆盖 1 条样本；accuracy 为 1.0。首次用旧指标 acc 的尝试被汇总核验拒绝，修正后评测同一道题。 |
| 三文件交付 | 由此次完成的 entry 与真实服务容量生成候选，公开导出入口在独立输出根发布 deployment.json、accuracy_plan.json 和 benchmark_plan.json，回执为 ready。 |
| 同一任务续接 | 环境探测在原镜像内成功。总入口校验原始评分回执和本次 analyze 子回执后返回 completed；续接前后 HTTP 取证索引摘要一致，新增推理请求为 0。 |
| 独立性能消费者 | 公开交接核验返回 ready。另一进程按交接 argv 启动同一镜像，执行 perf --help，读取放入工作目录的已导出 benchmark_plan.json，将结果写回宿主机可见的输出目录。已发布三文件的客户回执直接生成只读挂载的分支由离线回归覆盖。 |

新建服务和复用既有部署分两次运行。复用通过公开的阶段请求完成；既有服务的部署、启动与停止遵循其原所有者的生命周期。此次单题数据用于验收运行环境与证据流转。性能验收到 CLI 启动、计划读取和结果写回为止。未运行吞吐或延迟压测，也未设置 GPU 对比基线或精度目标。

Python 3.12.12 全量离线回归执行 1348 项，1343 项通过，5 项因可选 msProbe 或 MindIE Debugger 缺失跳过。可从仓库根执行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -v`。结构审计为 0 个错误、597 条软提示。[结构审查决定](CODE_QUALITY.md#机器策略基线与当前审查决定)

### Atlas A3 单次客户入口验收

2026-12-08，在 Atlas A3 的物理 ID 9 以独占 TP1 启动 Qwen3-4B。此机器的 npu-smi 26.1.1 使用双 Chip 布局，旧解析器在 HBM 表头拒绝现场数据。补齐 Phy-ID 与 NPU/Chip 进程关联后，81 项设备专项全部通过。随后全量离线回归执行 1351 项，1346 项通过，5 项因可选调试工具缺失跳过。

全新宿主控制 venv 使用 Python 3.14.7，EvalScope、Transformers 和 PyTorch 在控制解释器中均不可见。构建网络无法解析包源，验收用单独 CPU 容器生成 wheelhouse，再用镜像内原版安装脚本离线准备 EvalScope 1.15.1。客户入口开始后同一次 `migrate.py --task` 完成模型资产及数据准备、原生 tokenizer 预检、新服务部署、text/chat/stream 功能检查、GSM8K 单题评测和三份 JSON 导出。单题只发出一次正式评分请求，HTTP 200，原生 accuracy 1.0，1/1。三个文件的摘要与独立 ready 导出回执一致。性能交接核验返回 ready，独立进程按返回的 Docker argv 以只读挂载读取实际 benchmark_plan.json，将结果写入交接输出目录。

验收结束后通过 verify-agent 停止本次 owned 服务。等待设备读数稳定后，物理 ID 9 的 HBM 可用量恢复到启动前数值，计算进程与设备文件打开者均为空。原 13 个运行容器的 ID、镜像、PID、启动时间和重启计数核对一致。验收期间另一服务启动于物理 ID 4、5，未用到本次测试卡。

### L0 容器内 CPU 复算

2026-12-08，功能提交 `043931f5` 的全量离线回归运行 1310 项，1305 项通过、5 项跳过。离线客户入口回归覆盖宿主禁止导入 PyTorch、独立 CPU 子进程与不同挂载路径、Qwen3 prefill/decode、容差变更后重新取证、容器重启、张量损坏和预测未复现。该测试用替身模拟 NPU 与 Docker CLI。真机复核步骤见[在目标机器验收 L0](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#在目标机器验收-l0)。

### 已声明量化模型的部署验收

离线用例通过合成配置、权重头、HTTP、worker 和图重放记录，覆盖 Eager、FULL、PIECEWISE 的 TP1/TP2 证据判断，以及阶段 CLI 到量化回执的交接。运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_quantized*.py' -v`。合入本地 dev 时，Python 3.12 离线回归共 1308 项，1303 项通过，其中量化专项 21 项全部通过。其余 5 项因缺少可选的 msProbe 或 MindIE Debugger 跳过。目标机各组合的真实量化结果仍需独立验收。[目标机验收步骤](../skills/vllm-model-migration/skills/vllm-migration-execute/references/quantized-deployment.md)

### W8A8 Dense 三层精度诊断

运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_w8a8*.py' -v`。专项使用真实 PyTorch dispatcher、CPU 张量文件和容器 CPU 子进程，设备算子、进程组通信和 Docker CLI 使用替身。客户入口覆盖 GPU TP1／NPU TP2 静态与动态各自的 prefill、decode，以及 GPU TP2／NPU TP2。TP1 回归继续覆盖配方漂移时保留前两层结论、L0 到 L1 的量化和 GEMM 超差定位。[实机验收](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#w8a8-dense-的数值诊断)

TP2 专项覆盖局部 K 分片上的动态 scale、rank 0 bias、QKV 的 KV 复制、按 rank 拼接的 all-gather、缺少通信同伴、错误通信成员和误绑定的通信输入。客户入口验证单 rank GEMM 超差只复采该 rank，全组 all-reduce 超差使用一次 L1 复采。隔离进程直接导入部署副本的适配器，验证 worker 可以在没有宿主 Skill 的路径下加载。结构软提示主要来自配方校验、逐 rank 证据绑定和 TP 输入布局校验，阈值保持原值。

TP1 图扩展的客户入口覆盖静态与动态各自的 `FULL`、`PIECEWISE` prefill 和 decode。另验证 NPU FULL 可使用 GPU PIECEWISE 预测，以及 NPU 回退时保留前两层结果。worker 用例覆盖跨段真实 dispatcher 操作数、padding 裁剪、误绑定的逐 token scale、分段缺失或错序、同桶再次重放及静态和动态 AddRMSNorm+Quant。数值参考和独立原生复测的输入分别核对。[TP1 图实机验收](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#w8a8-tp1-图模式验收)

TP2 图扩展以现有客户入口覆盖静态和动态 W8A8 的 `FULL`、`PIECEWISE` prefill 与 decode，另用不同图模式的 GPU 预测进行续接。dispatcher 用例核对本地 GEMM 与行并行 all-reduce、跨段列并行 all-gather 的实际输入输出关系。受控超差覆盖单 rank GEMM、另一 rank 健康时的通信复采、错误 TP 组、误绑 rank 图位置及非输出 rank 回退。图通信采集归图 dispatcher 与量化操作数导出模块。TP 布局和 CPU 通信参考继续由既有 W8A8 TP 模块维护。结构软提示主要涉及图边界匹配及专项用例组织，硬阈值沿用现行策略。[TP2 图实机验收](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md#w8a8-tp2-图模式验收)

TP2 图扩展的全量离线回归运行 1392 项，1387 项通过、5 项跳过。随后补测健康 rank 的 L1 封存，W8A8 专项共 42 项通过。图采集专项 50 项、源码契约 52 项全部通过。结构审计 0 项错误、626 条软提示。目标机器上的真实 GPU/NPU 图前向、W8A8 双卡 HCCL 及原生 msProbe `acc_check` 待实机验收。

### 调试包缺失时自动安装

在临时 venv 中运行真实的 pip，用带摘要的测试 wheel 覆盖两包均缺、只缺其一、已安装复用、依赖冲突和并发安装。Docker 执行边界、上游下载和原生图扩展构建使用替身。专项用例可从仓库根目录运行。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/debug_tools -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/worker_capture -p test_preparation.py -v
```

现场可按部署报告里的 `detailed_report.debug_tools.receipt.path` 核对目标解释器、两个包的状态和安装摘要。设备上的原生 ACLGraph 扩展加载和实际采集留待真机验收。[NPU 部署验收步骤](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/contract.md#调试依赖自动准备) · [GPU 定点采集步骤](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/gpu-collection.md#gpu-调试依赖)

### 三层精度比较的离线回归

用 `python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q` 运行本地回归。质量输入覆盖历史基线、指标和逐题分数。Token 用相同与超差的预测核对容差边界、首差位置、质量复现和客户摘要。FULL、PIECEWISE 各覆盖 TP1 和 TP2 的图轨迹缺失场景，非输出 rank 缺项单列，预测原件摘要损坏则记录受影响的题目。张量回归覆盖历史计划 SHA256、L0 模块 CPU 重算，以及 L1 缺少部署和具有复测条件时的行为。L1 的设备调用由测试替身提供。

### 整图和分段图的精度流程

| 阶段 | 整图 FULL · Llama-3-8B-Instruct | 分段图 PIECEWISE · Qwen3.5-27B | 判定依据 |
| --- | --- | --- | --- |
| 客户部署 | TP1、TP2 均交付，6 次 text/chat/stream 请求通过 | TP1、TP2 均交付，6 次 text/chat/stream 请求通过 | 启动命令、请求的协议与语义、全部 rank 的实际图轨迹 |
| 独立采集 | 每次实际前向、每个 rank 重放 1 个整图 | 本次构建每次前向、每个 rank 顺序重放 65 个子图 | 请求绑定前向和接受步。按该模型与形状桶的捕获序列验收 |
| 第一层任务质量 | TP1、TP2 各自的 GPU 和 NPU 均为 0 分 | TP1、TP2 各自的 GPU 和 NPU 均为 0 分 | 对同一道 GSM8K 题核对原生评分与实际响应。四组均无退化题自动入选 |
| 第二层 Token 预测 | 冻结同题，TP1、TP2 的首步全词表 logits 最大绝对差分别为 0.21875、0.40625 | 同题分别为 0.359375、0.46875。TP2 的处理后概率在第 6 步首次超限 | 每组 16 个接受 ID 均一致。每步按相同前文比原始 logits 和处理后概率，核对全部 rank |
| 第三层 L0 模块与 L1 API | 两种 TP 都完成短输入定位。正式题 TP1 取得 257 个 L0 调用，选定的 1 个 L1 目标复现 | 两种 TP 都完成短输入定位。正式题 TP2 取得 758 个 L0 调用，14 个 L1 代表目标全部复现 | 逐调用绑定权重、输入、缓存与重放，分别保留原图对 CPU 和独立 acc_check 的结果及缺口 |
| 三步定界 | TP1、TP2 均通过，4 个生成响应已核回整图 | TP1、TP2 均通过，4 个生成响应已核回分段图 | Chat 与相同输入 ID 的原始 completion 各自绑定响应 ID。渲染、反解等无模型前向的步骤记为 `not_applicable` |

四个客户 `migrate.py` 任务均已完成真实部署，分别交付 deployment、accuracy_plan 和 benchmark_plan 三个 JSON。每个服务的 text、chat、stream 均通过协议与语义检查；12 次实际功能请求全部核实到各自的图轨迹。客户用例的输出预算为 64。Qwen TP1 显式使用每卡 3 GiB 图诊断快照预算，其余使用客户默认的 2 GiB。两个独立任务同时选中同一空闲端口时，后启动的任务检测到已有监听者，以独立 attempt 重试后完成交付。

本次设备组合是 Llama-3-8B-Instruct 的 FULL、Qwen3.5-27B 的 PIECEWISE，各测单机 TP1 和 TP2。GSM8K 使用 EvalScope 1.14.1、`main/test.jsonl#0` 和输出预算 16。四组均由真实 GPU HTTP 服务、NPU HTTP 服务各自完成一次评分，每端各有 18 次物理前向，包含只消费 prompt 的分块，生成并接受 16 个 Token。单端实际重放总数依次为 18、36、1170、2340。四组均为 0 分对 0 分；公开质量比较通过，自动 Token 选题数均为 0。原始 Chat 与原始 completion 的三步定界分别使用各自的服务响应 ID。层级诊断另用相同的 9-token 短输入，双端均生成 3 个 Token，四组在第 1 步都检出全词表首差。[逐配置数值与工具证据](MSPROBE_RUNTIME_CAPTURE.md#整图和分段图的精度流程)

9-token 短输入的第 1 个输出已在四个拓扑复现同前文的 GPU/NPU 首差。L0 逐调用计算 NPU 图输出与 CPU 参考，L1 从实际超限调用中选择代表目标。下表中“目标”可以包含多个实际 API 或后端边界。

| 模型、图模式与 TP | L0 通过 / 超限 | 已封存 L1 目标 / 选定 | 图中 API 或后端边界对 CPU | 独立 msProbe acc_check |
| --- | ---: | ---: | --- | --- |
| Llama FULL TP1 | 225 / 32 | 1 / 1 | 1 个 attention 边界超限 | 该边界缺少独立原生复测 |
| Llama FULL TP2 | 407 / 107 | 6 / 6 | 2 个 attention 边界超限，4 个 GEMM 和 4 个 all_reduce 通过 | 选定目标缺少独立原生复测 |
| Qwen PIECEWISE TP1 | 496 / 65 | 3 / 3 | 1 项通过，3 项超限，1 项缺少 CPU 参考证据 | 1 个 ATen.add.Tensor warning，原生 CSV 已封存 |
| Qwen PIECEWISE TP2 | 888 / 234 | 14 / 14 | 16 项通过，8 项超限，4 项缺少 CPU 参考证据 | 4 个 ATen.add.Tensor warning，原生 CSV 已封存 |

这些计数覆盖该前向有真实输入输出且有参考实现的调用。接口按模块路径、rank、调用序号和输入身份报告缺口。未提供可观察操作数的融合内部、未执行分支和没有 CPU 参考的叶模块均有独立状态。该轮设备验证使用公开首差比较及定点组件入口。真实质量题的自动选题数为 0，因业务退化而自然串行触发三层客户编排的情形由离线回归覆盖。

显式冻结同一道 GSM8K 评分题后，四个配置均核回 16 步 GPU/NPU 原图预测。该题另在 FULL TP1 和 PIECEWISE TP2 上沿第 1 步首差完成 L0/L1，分别比较了 257 和 758 个 L0 调用。正式题的逐配置误差、L1 原图与独立复测结果、形状桶预算造成的覆盖缺口见[真实评分题的 16 步预测及首差诊断](MSPROBE_RUNTIME_CAPTURE.md#由真实评分题冻结的-16-步预测)。

上述设备验收限于单机纯 TP、V1 同步调度、单个活动文本请求、BF16、贪心和冷前缀。多机、流水线并行、专家并行、异步并发与其他图后端需要各自的 rank、调度和状态归属证据。整图上的探针在捕图前加入，承载业务请求与第三层复测的实际图可以逐实例核对。旧服务在采集前已经覆写的中间值无法追溯。

2026-12-05 复核使用此前真实运行的 GPU 原件。按 SHA256 验过四组评分的 36 处 GPU 来源引用，再用公开 Token 比较入口重算四组共 64 个位置。每步的接受 ID、最大误差及对应词表位置均与归档记录一致。NPU 主机上的 290 个索引文件引用逐个核对通过，含 28 份原生 CSV。无紧凑覆盖摘要的旧版回执从已绑定的逐前向记录重新判定，缺 rank、多次 FULL 重放和运行时模式回退分别保留对应状态。

最终离线回归执行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -v`，1270 项中 1265 项通过，5 项因本机缺少可选 msProbe 或 MindIE Debugger 跳过。单独运行 source_contract 的 52 项均通过。结构审计为 0 个硬错误、572 条软提示。停服后，在 NPU 主机上用交付代码的公开 `validator.py --action analyze` 重读四份原生评分，每份均核回 1 个实际评分响应、0 个未核实样本。

部署框架的图模式控制编译和调度的执行单元，TP 把一个前向拆到多个设备，KV cache 与 GDN 状态让连续两个前向存在数据依赖。单台设备的某个模块输出、配置项、日志中的捕图次数，都不足以证明某个样本在全部设备上走了哪条路径。测量时把请求、引擎接受步、rank、重放、张量和跨步状态分别绑定。实机结果见[图模式采集记录](MSPROBE_RUNTIME_CAPTURE.md#整图和分段图的精度流程)。

### Qwen3-14B 的定点 attention 重放

修复提交 `364d9f6` 已合入本地 `dev`（`619c56a`）。该版本全量离线回归 1203 项，1200 项通过、3 项跳过。14 项专项用例全部通过，覆盖空分层槽表、缺少 MindIE 时在请求前阻断、两个写缓存入口、跨页读取和损坏原件。写侧用例在 CPU 张量上运行真实的 `MemoryWatchpoint`。

2026-12-04 在 Ascend 910B2、vLLM-Ascend 0.30.0、CANN 9.2.1、msProbe 26.0.0 和 MindIE Debugger 0.1.0 上复验了官方 Qwen3-14B BF16 权重，单卡同步 Eager，关闭前缀缓存。部署七项通过。短 prefill 的 24 个位置取得 40 条写记录；跨页 decode 取得 80 条写记录，覆盖先前 840 个位置（页大小 128，共 7 页）和位置 840 的当步写入。两份报告的 40 层历史及当步 K/V 均逐字节一致，开关观测时生成的 token 一致。

两次复验均为 `complete=true`、`result=mismatch`。各自 40 层的内外 attention 输出均已比较，均有元素超出现有 BF16 容差（`atol=1e-5`、`rtol=0.016`）。第 0 层内层 attention 在 prefill 和 decode 各有 399/122880 和 8/5120 个元素超限。独立 FP64 SDPA 复算了同一层的内层 attention，两组 CPU 重放均有 0 个元素超出相同容差。其余层和外层输出未做这项独立复核，超差环节仍待定位。

复验部署尝试 ID 为 `532af6ba3cf24609a23c99e6e9e29a4a`，两份模块报告的尝试 ID 分别为 `90bc48b187e04750a6d7ee52d70ad83f` 和 `af42e18d8c504a23ac91595c18fbdf59`。服务已通过 `verify-agent stop` 停止，回执 ID 为 `497cef50510449df98ab9d1b83f4bf56`。两份采集包可用于离线复核。[定点 attention 实机验收](../skills/vllm-model-migration/skills/vllm-precision-align/skills/verify-agent-plus/references/attention-replay.md)

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_alignment -p test_attention_replay.py -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/worker_capture -p test_attention_replay_preflight.py -v
```

### Qwen3-14B 的 L0 模块重算

2026-12-02，功能提交 `4edbded` 合入本地 `dev`（`3691e4d`）。该版本的全量离线回归共 1177 项，1174 项通过，3 项因解释器缺少可选 msProbe 跳过。

离线回归通过客户公开入口分别触发预填充和解码。使用 40 层、缩小宽度的 BF16 模型，保留 5:1 的查询头与 KV 头比例；每次前向产生并比较 565 次模块调用，包括根模块和独立词表投影。另用两层模型核验分块预填充、共享 RoPE、跨页历史、错误写槽和子模块输出损坏时的逐调用结果。[模块回归](../tests/vllm-model-migration/tensor_alignment/test_qwen3_l0.py) · [客户入口回归](../tests/vllm-model-migration/tensor_stage_cases/test_customer_module_cpu.py)

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_alignment -p test_qwen3_l0.py -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p test_customer_module_cpu.py -k qwen3 -v
```

两道题的历史 NPU 采集各有 563 条 `unresolved` 记录，另各有一次 `logits_processor` 因输出头对象无法封存而缺失。单独取两题中各 40 次 `AscendSiluAndMul` 的输入和输出，校验文件与张量值摘要后执行 CPU 激活参考，80 次均与 NPU 输出逐元素相等，最大绝对误差为 0。这项实物复核仅覆盖该激活函数。

2026-12-04，版本 `98b1bcc` 在 Ascend 910B2 上对 Qwen3-14B 单卡 BF16 同步 Eager 的固定输入执行 L0。预填充和解码各观察并比较了 565 次模块调用、885 个槽位，均无覆盖缺口。按冻结容差，预填充有 156 次调用超差，解码有 149 次超差。两阶段各有 40 个 MLP 使用 vLLM 的上游前向。从实际质量退化题自动选题、关联 GPU/NPU 首差仍需单独验收。归档 `report.json` 的 SHA256 为 `4f0119b6192c05d5bd46c40c3eb882f6249cdcaabd9ae99c31e4ac909e1e3b37`。[待验收范围](ROADMAP.md#客户三层精度实机验收)

### L0 的上游模块前向

在装有 CPU PyTorch、vLLM 和 Transformers 的解释器中，用以下两条命令验证当前安装包。第一条覆盖非默认 Softplus、多通道 PReLU、vLLM 原生父前向、Transformers 门控 MLP、错误布局和依赖缺失。第二条通过客户入口分别核对 40 层缩宽 BF16 用例的预填充和解码，每阶段 565 次模块调用、40 次完整 MLP，并核对单次 MLP 输出超差时的 L1 目标。两组均使用本地产生的张量。[上游前向用例](../tests/vllm-model-migration/tensor_alignment/test_upstream_forward.py) · [客户入口用例](../tests/vllm-model-migration/tensor_stage_cases/test_customer_module_cpu.py)

2026-12-04，使用基点 `8e569bf` 的 worker 与客户诊断请求生成旧格式的预填充和解码包。新旧比较器读取同一包，除输出报告路径外逐字段相同。用新版 worker 对相同输入重新采集，两阶段各 565 个调用身份、885 个槽位结果与基点一致，未覆盖数均为零。每阶段 40 个 MLP 运行了本地 Transformers 的父前向，单独的 vLLM 用例运行了本地 vLLM 的父前向。环境为 PyTorch 2.10.0、vLLM 0.19.1、Transformers 5.6.2。这次离线对照使用缩宽模型和合成张量。全尺寸模型的单卡运行见[Qwen3-14B 的 L0 模块重算](#qwen3-14b-的-l0-模块重算)。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_alignment -p test_upstream_forward.py -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p test_customer_module_cpu.py -k qwen3 -v
```

### Token 定向重跑的同步调度核验

2026-12-02，功能提交 `cdddae1` 合入本地 `dev`（`08a0891`）。全量离线回归共 1162 项，1159 项通过、3 项跳过。专项回归覆盖按目标 CLI 能力选择同步开关、引擎或任一 rank 缺少同步证据时整批零请求、预检后 worker 的 PID 被复用时拒绝 `arm`，以及将探测后生效的开关写入三文件交付。[同步调度用例](../tests/vllm-model-migration/token_alignment/test_sync_scheduling.py) · [四题阻断用例](../tests/vllm-model-migration/token_alignment/test_rerun.py) · [交付用例](../tests/vllm-model-migration/deployment/test_capture_handoff.py)

目标 vLLM 0.30.0 昇腾镜像上的单题真实采集仍待验收。实机核验需保留同一部署的 `check` 回执，以及同题 `arm`、HTTP 原件和 `seal` 返回的预测回执。

### msProbe 包装启动后的三文件交付

2026-12-02，修复 `c59ee33` 合入本地 `dev`（`e95a62b`）。全量离线回归运行 1149 项，1146 项通过，3 项因本机未加载可选 msProbe 跳过。

专项用例以合成部署回执调用客户交付入口。在采集目录已删除的条件下，`python -m`、`python -B -m` 和 `vllm serve` 三种原始启动形式均导出三个 JSON，回执为 `ready`，`deployment.json.server` 保留原始 vLLM 参数。包装路径、解释器或业务参数不符时，交付被阻塞，正式目录没有部分文件。客户 NPU 上从实际采集到三文件发布的完整链路仍待验收。[交付回归用例](../tests/vllm-model-migration/deployment/test_capture_handoff.py) · [进程快照核对契约](../skills/vllm-model-migration/references/tuning-handoff.md#cann-的两种证据来源)

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration -p test_capture_handoff.py -v
```

### 采集协议 2 的挂点与 Token 归属

2026-12-01，功能提交 `4183c82` 合入本地 `dev`（`ebebc38`）。全量离线回归运行 1144 项，1141 项通过，3 项因当前解释器缺少可选 msProbe 跳过。复验命令为 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q`。结构审计报告 0 个错误、498 条软提示。

本机另用 vLLM 0.19.1 的真实调度器回调验证停止条件。输出上限设为两个 Token，第一次提交候选 `[7]`，第二次提交 `[7, 19]`。请求最终输出 `[7, 7]`，两条接受回执的输出序号分别为 0 和 1，各自指向本次调度的前向。候选 19 在引擎截断后没有进入回执。独立回归还检查了缺失输出历史、未完成的前向以及相邻步骤的向量互换。[调度与前向用例](../tests/vllm-model-migration/worker_capture/test_worker_events.py) · [预测向量归属用例](../tests/vllm-model-migration/worker_capture/binding_cases/test_prediction_origin.py)

本次合入的验证覆盖本地回归和 CPU 回调。最终提交在目标 NPU 镜像上的端到端复验仍待完成。以往设备验收的模型、版本与运行模式见[运行时采集交付记录](MSPROBE_RUNTIME_CAPTURE.md)。

### 部署前观察检查与重试复用

2026-11-30，功能提交 `dac852c` 的离线回归运行 1123 项。合入自动语义判定改动后的本地 `dev`（`0574787`）运行 1129 项，1126 项通过，3 项因缺少可选 msProbe 跳过。执行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q` 可复验。结构审计为 0 个错误、491 条软提示。与上一基准相比净增 13 条软提示，涉及输入校验、证据复用、迁移路线及测试。按审计结果收紧了 52 项已有指标基线。真实昇腾镜像启动耗时和双卡通信仍待实机测量。

普通运行和只读检查接收同一份含七处错误的观察，两条路径都在创建输出目录前返回字段清单。摘要用例使用两个分别为 5 字节和 6 字节的分片，首次计算读取 11 字节，重复校验读取 0 字节，等长改写第二个分片并还原修改时间后仅重读 6 字节。两个 C-Eval 子集共享一次文件复制，仍分别选取 2 题和 5 题。[部署专项用例](../tests/vllm-model-migration/deployment/) · [各阶段检查和复用条件](../skills/vllm-model-migration/references/deployment-checks.md)

### 部署算术用例的语义验收

2026-11-30，在 `0574787` 上执行以下两条命令，6 项语义用例和 1 项复核回执用例均通过。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/functional -p test_generation.py -k SemanticAcceptanceTests -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/deployment -p test_reuse_contracts.py -k test_finalize_checks_current_raw_bytes_without_second_review -v
```

模拟接口返回预设完整答案时，三个用例的协议和语义均通过。仅流式回答使用其他措辞时，只需复核该条。生成截断、空回答、输入 token 数不符或缺少流结束标记时，协议检查失败。带证据绑定的回执可直接核验，改动原始响应后核验失败。真实 NPU 部署的节时仍待同环境测量。[语义验收用例](../tests/vllm-model-migration/functional/test_generation.py) · [复核回执用例](../tests/vllm-model-migration/deployment/test_reuse_contracts.py)

### 自有 Docker 服务启动失败

2026-11-30，修复提交 `df4e15d` 的 22 项启动回归全部通过。可用 `python3.12 -B -m unittest discover -s tests/vllm-model-migration/functional -p test_startup_monitor.py -v` 复验。真实 Python 子进程的参数解析失败返回退出码 2，信号终止保留信号编号。模拟容器持续运行时，部署入口在下一轮报告进程退出。模拟进程持续加载时，可在就绪预算的最后一轮成功。失败回执用例检查通信错误原文、脱敏摘要、取日志失败和取消后的资源清理。[启动回归](../tests/vllm-model-migration/functional/test_startup_monitor.py)

本次全量离线回归共 1112 项，1109 项通过，3 项因缺少可选 msProbe 跳过。测试在 Docker CLI 边界使用替身，双卡通信错误使用模拟日志。真实 Docker、vLLM 权重加载和 NPU 通信仍待环境验收。结构审计为 0 个错误、478 条软提示。新增的一条来自 `verification/runtime` 的 11 个直属源码文件，其中 `startup.py` 需要独立在容器的目标 Python 中执行。阈值保持原值。[启动监控契约](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/contract.md#docker-服务就绪前的退出)

### vLLM 镜像实测版本与部署交接

2026-11-30，`9140981` 的[全量离线回归](#路径兼容回归)共运行 1090 项，1087 项通过，3 项因缺少可选 msProbe 跳过。结构审计为 0 个错误、477 条软提示。真实客户镜像与 NPU 端到端验收仍待完成。

九组目标与实测版本覆盖了相同版本、构建后缀、公开版本及 rc/dev/post 差异。迁移和部署均接受这些组合，公开 `register.py` 初检和 `check.py` 复验均记录完整实测版本。vLLM-Ascend 不匹配、注册表或模型实现摘要错误、最终载体版本偏离镜像探测记录的用例仍会阻塞。[版本与注册用例](../tests/vllm-model-migration/test_customer_runtime.py)

续接用例复用注册结果后，精度阶段和三文件导出器都从部署交接读到 `0.30.1+vendor`，导出回执为 `ready`。[续接与导出用例](../tests/vllm-model-migration/test_container_registration_continuation.py)

### 第一层成绩与 Token 选题

2026-11-30 合入本地 `dev` 的版本 `16adf60` 已完成[全量离线回归](#路径兼容回归)，1087 项中 1084 项通过，3 项因缺少可选 msProbe 跳过。结构审计为 0 个错误、477 条软提示。

运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration/task_quality -p 'test_*.py' -q`。152 项离线用例通过。两个范围的总分同为 50%、唯一共同题从答对变成答错时，公开普通评测入口新增正式请求数为零，客户回执保留两个独立结论，Token 入口仅选中该题。普通回执用例还覆盖了只有 NPU 总分时从 GPU 明细还原成绩，以及比例和百分数子集的合并。[交集与公开阶段测试](../tests/vllm-model-migration/task_quality/ordinary_cases/)

### NPU/CPU 第三层诊断

[客户续接用例](../tests/vllm-model-migration/tensor_stage_cases/test_customer_module_cpu.py)给同一模块安排两次调用，只让第二次的输出超限。客户入口使用已签发的诊断重新采集目标步，在模拟采集容器的独立进程中执行 Linear 的 CPU 前向，仅将超差的第二次调用交给 L1。放宽容差后，测试核对两轮的采集引用、`attempt_id`、`trace_id` 和 `forward_id` 均不同。该例第二轮判为 `aligned`，L1 清单为空，首轮质量结论与 Token 报告沿用。

| 验证入口 | 观察结果 |
| --- | --- |
| [目标前向采集](../tests/vllm-model-migration/worker_capture/diagnostic_cases/) | 双 rank 模拟服务经公开采集会话完成 L0 封存和 L1 单调用定向。重放预测偏离或原始张量损坏时保留证据缺口。 |
| [CPU 模块](../tests/vllm-model-migration/tensor_alignment/test_module_cpu.py) | 使用 CPU PyTorch 执行模块、验证原地操作前的输入、逐槽容差及单机 TP 的分片与归并。 |
| [API 复测](../tests/vllm-model-migration/tensor_alignment/test_api_cpu.py) | 使用测试替身在独立子进程读取实体输入，核对设备映射、原生前向 CSV、多输出、超限、警告、无 CPU 对照和执行错误。 |

执行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py'` 可覆盖以上入口。第三层实现时全仓离线运行 1075 项，1072 项通过，3 项因测试环境缺少可选 msProbe 跳过。24 个公开 CLI 的帮助检查通过。结构审计为 0 个错误、476 条软提示。实机验收需有启用了本版采集适配器的 NPU 服务及可复现的首差题目。[运行契约](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md)

### 数据集级评测与客户成绩交集

从仓库根执行以下用例。第一组覆盖同名数据集的双工具路由、阻塞隔离和三文件资格。第二组使用普通评测格式的本地证据验证子集和逐题交集、只读复核及来源变化。第三组检查同前文首差如何生成待采集的 NPU/CPU 请求。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/evaluation -p test_dataset_routing.py
python3.12 -B -m unittest discover -s tests/vllm-model-migration/task_quality -p 'test_*.py'
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p 'test_customer_*.py'
```

[跨三层回归](../tests/vllm-model-migration/task_quality/ordinary_cases/test_three_layers.py)向质量、Token 和张量阶段传递同一组本地合成证据。第一层复核普通原生文件并判为失败，正式评分请求数为 0。GPU/NPU 预测在同一题的第 2 个 Token 出现首差，第三层签发的待采集请求引用该子集的原始 NPU 回执。

数据集级路由接入时全仓离线回归共 1033 项，其中 1030 项通过，3 项因缺少可选 msProbe 跳过。24 个公开 CLI 的帮助入口及 3 个客户模板的独立副本计划检查通过。结构审计为 0 个错误、444 个复核提示。真实 GPU/NPU 联调和第三层设备采集仍待验证。

### 普通精度评测与三步定界的独立汇总

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration/diagnosis -q
python3 -B -m unittest discover -s tests/vllm-model-migration/demarcation_cases -q
```

[阶段回执用例](../tests/vllm-model-migration/diagnosis/test_stage_summary.py)使用本地模拟 HTTP 服务，分别把评测目标设为通过和失败。两次运行都从单题报告读到 `TOOL_PARSER`，普通阶段成功发布回执，总入口校验接受各自的评测结论。用例还覆盖评测与诊断同名、显式与自动定界、定界超时、旧版台账，以及报告损坏或绑定错误题目的拒收。这里验证的是委托、汇总和回执核验，真实服务上的分类还需用可复现的异常请求验证。

### 三阶段精度结论与仅补张量的续接

[客户入口离线用例](../tests/vllm-model-migration/tensor_stage_cases/test_customer_verdicts.py)使用自定义数据集验证 GPU 总分 0.80、NPU 总分 0.79、默认允许退化 0.008 时首轮失败。两端第 2 个输出位置的同前文预测出现差异，客户回执关联逐题比较和 NPU/CPU 诊断请求。部署与预测记录由夹具提供。

运行以下离线专项，低精度 CPU 兼容路径和 FP8 比例另有独立用例。缺少可选 msProbe 时，原生适配器专项的相关用例会跳过。

```bash
for suite in task_quality token_alignment tensor_alignment tensor_stage_cases
do
    python3 -B -m unittest discover -s "tests/vllm-model-migration/$suite" -q || exit 1
done
```

主题分支全量离线回归收集 942 项。合入客户三层回执汇总后再次收集 949 项，947 项通过，2 项因缺少可选 msProbe 跳过。集成版本同时验证逐题证据隔离、来源未声明和 CPU 参考缺失时保留已确认的双端张量结论。当前诊断测试包已配置业务模块的导入路径，可直接从仓库根运行[全量发现命令](#路径兼容回归)。真实 GPU/NPU 双端采集与 FP8 初始容差的设备校准待实机验证。

### 单卡与单机纯 TP 的三层对齐

[客户入口回归](../tests/vllm-model-migration/tensor_stage_cases/test_customer_tp.py)用合成记录验证同前文首差及 NPU 拓扑如何传入诊断请求。[三文件交付用例](../tests/vllm-model-migration/task_quality/test_customer_conclusion.py)使用部署夹具，检查首轮质量失败后满足条件的普通评测仍可导出。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p 'test_customer_tp.py' -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/worker_capture/parallel_cases -p 'test_precision_tp.py' -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/gpu_collection -p 'test_*.py' -v
```

多卡 worker 测试以 TP=2、4、8 检查调度、输出 rank 与各卡原件索引。GPU 工具的原生张量钩子用例需要 CPU PyTorch 和 msProbe。实机验收另需同一台机器的空闲 TP 设备、原模型及数据集，分别记录基础服务和采集服务的输入、实际接受的 Token、同题得分以及各 rank 的前向和物理卡身份。GPU 服务器上的采集命令见[客户 GPU 单机采集](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/gpu-collection.md)。

2026-11-28 合入本地 `dev` 的版本（`fed5719`）全量离线回归 1008 项通过。客户入口的双卡比较使用两端合成数据，GPU 采集工具在本地用模拟 worker 验证。Llama-3-8B-Instruct / GSM8K 的 NPU 双卡验收在服务启动前受阻，CANN 设备初始化返回 `aclInit failed: 500000`，驱动报告设备占用冲突。当次未取得 TP=2 实机评分、逐步预测或两个 rank 的目标张量。真实 CUDA 采集也待验收。

### 客户总回执的三层结论

在仓库根运行以下离线回归。第一组核对同层不同题、同题不同槽位上的差异与缺项，以及容差变化和单份损坏报告的影响范围。第二组使用公开客户入口完成阻塞交付与旧任务续接，核对终端 JSON 和落盘摘要。续接只调整张量容差时，已发布的三个文件、Token 差异及首轮质量失败仍可核验，新请求保留显式容差。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p test_alignment_summary.py -v
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p 'test_customer_*.py' -v
```

### 单卡 Eager 批次的联合数值采集

同一批次专项覆盖同步与异步身份及数值。异步用例令两个 Future 逆序完成并更换成员行，核对接受的输出序号、被丢弃的候选、延迟写盘与再次 seal。数值测试通过公开入口给两个重复 Token 分配不同 BF16 激活，并读回各自的字节。它还覆盖未知张量轴、密集投影的共享权重、摘要变化、缺少一个成员的 logits、不同物理槽、多请求的 GDN 续块与冷初态、MLA 子批起点和成员预算。全量离线回归 886 项通过，批次专项 27 项通过，独立 `source_contract` 52 项通过。异步专项还覆盖引擎发出 `ENGINE_CORE_DEAD` 后的失败回执。逆序完成由离线用例构造。设备上已观察到的共享前向、在途前向及单前向数值见[异步批次实机记录](MSPROBE_RUNTIME_CAPTURE.md#单卡-eager-的异步批次采集)。

### 批次与请求的身份映射

运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration/worker_capture/batch_cases -p 'test_*.py' -v`。公开会话用例让独立 worker 进程接收带身份的调度结果；A 提前封存，B 继续运行。两条查询分别取回同一前向的重复 Token 和无输出分块。用例也检查三成员重排、padding、采样行互换、缺少实际执行、未登记成员、摘要变化与在途请求租约。采集入口见[批次身份](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#查询同一次前向中的多个请求)。

### 2026-11-26 客户 task.json 的三层精度对齐

当时的客户入口回归直接读取[三层示例](../skills/vllm-model-migration/assets/three-level-alignment.example.json)，隔离模型部署和首轮测量，使用合成质量报告和预测包，实际执行 Token 与张量阶段 CLI。示例的两项 Token 容差定位到第 2 个输出，显式 `tensor_alignment: {}` 使用同一份质量报告和 Token 报告生成采集计划，当时缺 GPU 张量包时该题为 `awaiting_gpu`。现行客户入口见[第三层诊断回归](#npucpu-第三层诊断)。[字段合成回归](../tests/vllm-model-migration/test_prompt_resolution.py)检查空基线、等价声明、真实冲突和普通续接的证据摘要。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p 'test_customer_dispatch.py' -v
```

Python 3.12 全量离线回归 859 项通过，无跳过。独立运行的任务质量专项 119 项、张量阶段专项 21 项、`source_contract` 专项 52 项通过。结构审计为 0 个错误、363 条软提示。真实 GPU/NPU 模型部署与精度测量不在本次验证范围内。

### 2026-11-26 客户回执的任务质量结论

在仓库根运行 `python3.12 -B -m unittest discover -s tests/vllm-model-migration/task_quality -p test_customer_conclusion.py -v`。客户入口用例读取合成的首轮质量报告，通过实际导出入口发布三个 JSON，检查每个文件的摘要、退出码 0，以及终端和落盘回执完全一致。GPU 准确率 80%、NPU 准确率 78%、允许下降 1 个百分点时，两处 `summary` 均以“任务已完成，任务质量未达标”开头。仅性能交付也经过同一导出入口。

专项还覆盖有限范围达标、只有分差、失败与缺项并存、中断、报告摘要变化和旧回执只记录部分基线。[旧回执续接用例](../tests/vllm-model-migration/tensor_stage_cases/test_customer_resume.py)从绑定的首轮报告恢复失败结论，即使新一轮张量诊断已对齐。Python 3.12 全量离线回归 840 项通过，独立运行的任务质量专项 119 项通过。客户用例使用合成数据。结构审计为 0 个错误、358 条软提示，新增一条来自回执检查原报告的完成状态、测量有效性和约定目标覆盖范围。

### 2026-11-26 单卡跨请求前缀缓存命中

在 Python 3.12、CPU PyTorch 和 msProbe 26.0.0 的环境中，全量离线回归 840 项通过，单独运行的 `source_contract` 52 项通过。结构审计报告 0 个错误、364 条软提示。

前缀专项的 13 项用例覆盖块被回收或重置、相同哈希对应不同物理块、重复 Token、命中后仍须计算的尾部、两次前向间的 GDN 状态复制、部分字节缺失及封存后文件损坏。用同一个公开读取入口检查命中位置、消费请求的后缀及输出序号。[前缀专项用例](../tests/vllm-model-migration/worker_capture/prefix_cases/) · [查询契约](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#跨请求前缀缓存命中)

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration/worker_capture/prefix_cases -p 'test_*.py' -q
```

### 2026-11-25 运行时张量与算子对齐

2026-11-25，张量与算子对齐合入本地 `dev`（`a115d86`）。Python 3.12 使用 CPU PyTorch 和 msProbe 运行全量离线回归，827 项通过，另行复跑的 `source_contract` 52 项通过。源码结构审计为 0 个错误、357 条软提示。各专项的设备、数据来源和历史版本见下文。

在维护仓库根目录运行下面的生成器。它按失败题号构造 GPU 和 NPU 数据，将评分证据、两端预测、调用映射、张量文件和公开阶段回执保存到指定的新目录。

```bash
python3.12 -B tests/vllm-model-migration/tensor_stage_cases/build_tensor_stage_fixture.py --output "$(mktemp -d)/fixture"
```

专项回归覆盖同端预测重放、CPU 标量配置冲突、畸形或错题采集包的隔离。模拟样例中，第 2 个输出的原始 logits 已偏离，实际接受 ID 相同。GPU 的 `add0.y[1,0]` 由 4 调整到 8，运行时输入的 CPU FP64 重算结果为 4。正常对照通过，人工扰动时 4 个元素中有 1 个超限，放宽到绝对容差 4 可复用相同采集清单。独立 runtime 钩子测试通过硬件无关的 PyTorch 运行，需将已安装的 msProbe 加入测试解释器的模块路径。在维护仓库根目录可运行以下完整套件及专项。

```bash
python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_alignment -p 'test_*.py' -q
python3.12 -B -m unittest discover -s tests/vllm-model-migration/tensor_stage_cases -p 'test_*.py' -q
```

按子集稳定题号、共享运行前文和可观察边界复核。此处使用的运行时样例属于模拟资产。实际 GPU 和 NPU 端到端效果须在真实运行环境执行。[阶段回执、设备范围与复算](../skills/vllm-model-migration/skills/vllm-precision-align/references/tensor.md)

### 2026-11-25 单机可变卡数 TP 采集（离线）

运行 `python3 -B -m unittest discover -s tests/vllm-model-migration/worker_capture/parallel_cases -p 'test_*.py' -q`。2、4、8 个本地进程分别验证同一调度的前向编号传递。4、8 个模拟 worker 的完整会话从公开 CLI 封存后，按同一个输出 Token 查回每个 rank 独有的缓存值。八卡用例还用 CPU PyTorch 读取原生格式的张量，覆盖成员绑定被改写、文件串卡、缺前向和封存后文件丢失，逐项核对完好 rank 仍可读取。

该组测试使用乱序、不连续的物理卡编号和合成证据。四卡、八卡模型推理、HCCL 建组和设备端采集仍待实机验证。[离线会话用例](../tests/vllm-model-migration/worker_capture/parallel_cases/test_tp_session.py) · [卡数和设备映射](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#单机张量并行联合采集)

全量离线回归 720 项通过，其中多卡专项 26 项。独立复跑的 52 项 `source_contract` 全部通过。结构审计有 0 个错误、303 条软提示。本次新增一条提示来自 `seal_members` 核对登记和封存时的成员数及逐 rank 身份，复杂度为 12，硬阈值为 15。

### 2026-11-25 Token 首个异常定位

在昇腾 910B2 单卡同步 Eager 上运行 Llama-3-8B-Instruct，使用 EvalScope 1.14.1 和 GSM8K 的 `default/test.jsonl#0`。为检查代码，生成预算设为 3，GPU 成绩与预测包均为人工构造。首轮 NPU 原生准确率为 0，GPU 测试分数为 1，质量报告显示可比、未达标。正式复测仅发出一个推理请求，实际输入 593 个 Token，输出 `[10267, 596, 1464]`，结束原因为 `length`。两轮各评分一次。新阶段选题入口单独从同一份质量报告定界并绑定到该题。

| GPU 测试数据 | 预期与实际 |
| --- | --- |
| 复制 NPU 三个位置的全词表预测 | 三步均匹配，首异常为空，未触发 CPU 前向 |
| 只给第一个输出位置、词表 ID 0 的 raw logit 加 4 | 两端该步均选 10267，首异常为 1；零绝对容差下测得原始分差 4，同权重 CPU FP32 完成该步 logits 和概率复核 |

服务停止回执为成功，端口关闭且本卡无计算进程。随后用实机的四次前向在 CPU 回放改进后的 worker，验证无输出的预填充分块写入零个向量。其余三步的六个向量与实机参考逐文件 SHA256 相同，共 3,847,680 字节；实机初版包含该分块的额外一对向量。Python 3.12 全量离线回归 755 项通过，其中 Token 专项 50 项。独立 source_contract 52 项通过，结构审计 0 个错误、320 条软提示。专项回归及固定的 11 组人工输入见[Token 对齐测试](../tests/vllm-model-migration/token_alignment/)。

### 2026-11-25 任务质量对齐单题验收

实机验收从 `precision.py --action quality` 进入精度阶段，在昇腾 910B2 上使用 Qwen3.5-27B、EvalScope 1.14.1 和 GSM8K 原生任务 v1.1。正式题库只有测试集首题 `test.jsonl#0`，参考答案为 18。四个训练样本用于构造原生提示。

| 环节 | 实测 |
| --- | --- |
| 准备与服务 | 输入准备 2.48 秒。启动与探测命令耗时 478.94 秒，退出码为 1。服务日志记录了一次启动探测请求，随后服务完成了正式评测请求 |
| 单题质量重跑 | 服务端访问日志新增 1 次正式推理，EvalScope 的原生 `accuracy` 为 1/1。单请求耗时 32.82 秒，首次质量流程共 274.60 秒，包含服务与模型资产身份核验 |
| 同基线复用 | 精度阶段重新选择并验证第一次的原生回执，标记 `reused`。耗时 0.38 秒，服务端新增正式推理 0 次，两份报告的分项和结论一致 |
| 采集与原始结论 | 实际启动配置关闭 worker 采集，质量任务直连服务，`collect_perf=false`，未创建 HTTP 正文捕获目录。初次填报的 GPU 分数按参考答案构造，缺少 GPU 原生凭证，相对目标为 `not_evaluated`。验收专用服务已停止 |
| 无客户基线 | 分别用仓库 ID 和裸模型名检索。裸名 `qwen3.5-27B` 在本轮索引命中 4 个同名仓库，读取到 3 份模型卡，另 1 份读取失败。检索用时 9.98 秒，未取得完整 GPU 原生记录，质量对齐单独记为未评估，专用推理为 0 次 |

为验证比较代码，另用两份合成 GPU 归档复用上述 NPU 原生回执，正式推理新增 0 次。在零容差下，GPU 分数分别设为 1 和 0，两次比较的 NPU 分数均为 1。总分和 `default` 分项均达标，逐题结果分别为保持正确、错变对。离线失败用例的两侧分数均为合成数据，三题准确率从 2/3 降至 1/3，零容差结论为 `fail`，其中两题对变错、一题错变对。实际 GPU 与 NPU 的精度对齐仍待同条件 GPU 实测数据验证。

客户总入口 `migrate.py --task --context` 的离线验证用固定回执代替上游部署和普通精度评测。模拟公开基线不可用时，质量项为 `not_evaluated`，客户流程继续生成并校验三个交付 JSON。后续同一类客户入口的真实新部署与三文件交付见[Atlas A3 单次客户入口验收](#atlas-a3-单次客户入口验收)。

全量离线回归 705 项通过，其中任务质量专项 106 项，另独立复跑了全量中的 52 项 `source_contract`。多子集、连续分值、阈值相等、公开基线来源歧义、历史题库和已发布容差均有离线回归。结构审计为 0 个错误、302 条软提示。[任务质量回归用例](../tests/vllm-model-migration/task_quality/) · [软提示处理依据](CODE_QUALITY.md#机器策略基线与当前审查决定)

### 2026-11-25 单卡 Eager 的 MLA 缓存

全量离线回归 599 项，独立 `source_contract` 52 项通过。`worker_capture/cache_cases/test_mla*.py` 覆盖后端识别、跨页写槽、历史加载、分量错绑、预算不足和已封存文件损坏。公开查询验证同一次前向仍能读取完好分量。字段与模式范围见[MLA 采集契约](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#单卡同步-eager-的-mla-缓存)。

### 2026-11-24 单卡 ACLGraph

全量离线回归 592 项、独立 `source_contract` 52 项通过。图模式用例位于 `worker_capture/graph_cases`。单卡实机覆盖 Llama 整图、Qwen 分段图，以及两种模型的整段 prefill、分块 prefill 和连续 decode。正式请求的 Token 对照、重放次数和缓存原值核验见[单卡 ACLGraph 实测记录](MSPROBE_RUNTIME_CAPTURE.md#单卡-aclgraph-纯文本生成)。

### 2026-11-24 双卡图文、SSE 与固定 seed 采样

完整离线回归 539 项、独立 source_contract 52 项通过。新增 13 项覆盖图像占位及融合掩码、跨块图像来源、双 rank 多轴位置一致性、流式事件与输出序号对应、客户端断流、随机采样元数据及实际非最大概率候选、图像摘要与失败写盘的预算记账。测试位于 `worker_capture/generation_cases`，随本页的 unittest discovery 执行。两种采集工具的分工和公开查询参数见[双卡生成采集契约](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#双卡图文流式与固定-seed-采样)。

实机验收封存了 Llama 的两组开关对照和 Qwen 红图的关闭观测请求。各组输出、按层回查结果及收口时的覆盖范围见[双卡生成实测记录](MSPROBE_RUNTIME_CAPTURE.md#双卡图文流式和固定-seed-生成)。

### 单机双卡 TP=2

本次实现已运行本页全量离线回归（526 项）和独立 source_contract 专项（52 项），均通过。结构审计为 0 个错误、222 个软提示。

双卡专项覆盖跨进程实际传递同一前向标识、重复 Token、无输出分块、非输出 rank 的实际张量、错绑目录、缺 rank、错位输入、损坏快照、整数预算分配和观测失败隔离。使用本页全量 unittest discovery 和独立 source_contract 入口。单机双卡的设备证据及采集范围见[运行时实测记录](MSPROBE_RUNTIME_CAPTURE.md#单机双卡张量并行)。

### 2026-11-23 架构识别和联合采集

全量离线回归包含 505 项。新增回归覆盖配置和加载实例层数核对、64 层混合栈、另一种模块路径、共享实例或歧义、同前向按层查询、预算不足和快照摘要错误。目标镜像中另外使用真实 msProbe 和 mindie-debugger，在小宽度随机权重的 Transformers Qwen3.5、Llama 和 GPT-2 上核对逐层输入输出、缓存状态及关闭/开启观测的 logits。CPU 用例分别执行 64、4、3 层，设备算子的槽位验证另按 NPU 实机结果记录。

真实 NPU 对照使用 Qwen3.5-27B 和 Llama-3-8B-Instruct 原始权重、单 rank、BF16、同步 Eager、Model Runner V1。对同一模型的两个请求都开启 msProbe，并使用相同的 Chat 输入和 greedy 参数。两模型在开启与关闭缓存观测时各自输出的 Token ID 都为 `[19, 11]`，其第二个输出的联合采集分别覆盖 64 和 32 个文本层。数据范围见[采集记录](MSPROBE_RUNTIME_CAPTURE.md#按实际层结构联合采集)。

### 2026-11-23 冷前缀完整请求

用 `python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q` 运行 515 项完整离线回归，另行执行的 52 项 source_contract 通过。新增会话用例覆盖无输出分块、长度为一的最后一块、首个输出、连续 decode、重复 Token ID、提前 EOS、查询选择器和原生数据摘要变化。CPU 张量用例核对跨页 K/V、写错槽、GDN 清零或续块、物理状态更新、单前向和请求总预算。实机验收应同时记录实际调度、逐前向层覆盖、公开入口能读回的原值、msProbe 与缓存分别落盘的字节及相同输入的输出序列。[查询与预算契约](../skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/references/runtime-capture.md#从完整请求回查每次前向)。

### 2026-11-21 V1 decode 缓存采集

使用 Python 3.12 和 CPU PyTorch，按本页的 unittest discovery 运行全量 498 项、worker_capture 64 项、source_contract 52 项，全部通过。公开 `capture-session` 和 `capture-read` 覆盖单次 HTTP、指定输出序号、两层共六份写后或前后数值、计划错位和部分失败封存。使用上游 Python 方法原文和真实 MemoryWatchpoint 的复核范围见[采集记录](MSPROBE_RUNTIME_CAPTURE.md#v1-单次-decode-的缓存采集)。本轮未运行目标 NPU。

结构审计 0 errors、196 warnings，开发基线为 194 warnings。新增两处软提示分别来自缓存观测摘要交叉校验和原始数值文件解码，两者复杂度均为 11。生产数据读取仍校验普通文件、SHA256、长度和数值类型。已用原生成器登记资源，策略和硬阈值保持原值。

### 2026-11-17 msProbe 实机闭环修复

修复启动导入遮蔽、新会话目录写入顺序和目标 chat serving 适配，并补齐编译装饰器直接 Eager 调用的模块采集及原生 None/空容器返回值解析。采集专项 52 项、全量 486 项、source_contract 52 项通过；结构审计 0 errors、194 warnings。RED/GREEN、范围与实机边界见[修复记录](MSPROBE_RUNTIME_CAPTURE.md#2026-11-17-实机闭环修复)。

### 2026-11-17 msProbe 运行时采集拆分

独立专项 42 项通过，含 9 项不读取 GPU 基线、不导入评测 SDK 的公开会话闭环。测试范围、替身与实机边界见[采集交付记录](MSPROBE_RUNTIME_CAPTURE.md#2026-11-17-离线验收)。源码及契约仅扩展 verify-agent，评测流程保留原版。全量回归及结构审计仍按下列命令执行；本机离线结果不能替代真实 NPU 验收。

### 2026-11-05 客户缺省镜像

在 `a308630` 的独立代码副本上，原有 390 项测试通过。新实现的全量离线回归通过 434 项，其中 `source_contract` 专项通过 52 项。用以下命令复验：

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration/source_contract -p 'test_*.py' -q
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q
```

该版本的 12 个业务 Skill 共 339 个受版本管理的文件。静态检查覆盖 253 个 Python 文件、42 个 JSON 文件和 2 个 shell 脚本，20 个公开 CLI 均通过 `--help` 检查。

客户流程集成用例经过实际公开镜像发现、准备阶段及镜像任务 CLI，Quay 和 Docker 使用离线替身。离线验证覆盖跨页选版、正式／修订／RC 数字排序、Agent 引用或 image ID 冲突时在拉取前阻塞、按平台 digest 拉取，以及按多架构索引预拉后零次拉取复用。另用原代码生成整体阻塞、镜像已完成的准备回执，升级后沿用该镜像并复核本地缓存。实际目标主机的拉取、部署和 NPU 验收仍待执行。

Quay 分页与排序归准备阶段，客户默认值模块绑定选中身份与历史回执，镜像任务核验 Docker 内容。改动前结构审计有一项既有基线须收紧（精度结果模块 89→87 行）。按仓库命令记录新文件和实际指标后，普通审计为 0 项错误、177 项软提示；策略和硬阈值不变。阶段镜像来源复核保留在原职责内，其复杂度由 15 降至 12。

### 2026-11-03 共享 NPU 与此前验证

下表保留 2026-11-03 共享 NPU 功能提交 `1ec7ff8` 合入本地 `dev`（`e182114`）时的验证结果。当时已包含空闲优先共享部署、容量观察、镜像预检、设备映射和数据准备修复。命令与审查见[共享实现记录](SHARED_NPU_IMPLEMENTATION.md#验证与审查记录)。

表中实机记录对应当时选定的模型和环境。真实共享启动、服务当前存活状态和完整客户交付均须单独验收。

| 检查 | 2026-11-03 验证结果 | 证明边界 |
| --- | --- | --- |
| 标准库回归 | 390 项通过，无跳过；含新增共享专项27项，设备专项合计78项 | 包含空闲优先/混合/四卡全占用、5%预留、逐卡短板、启动前资源变化、运行归属、用户决策及三文件交接；设备和服务边界使用替身，不证明真实共享部署 |
| 静态语法 | 249 Python、42 JSON、2 shell 通过 | 不导入原生评测 SDK、不加载模型 |
| 公开 CLI | 20 个 help；12 个主入口计划、7 个辅助计划及客户计划在回归中通过 | 不同 cwd、中文/空格搬迁副本、清除 PYTHONPATH；计划不证明业务就绪 |
| 业务静态资源 | 12 个 Skill、335 个文件，搬迁与注册复制回归核对路径、字节与权限 | 完整副本可复核，不证明宿主发现或目标运行 |
| 开发技能与文档 | 12 个开发技能、37 项资源依赖闭包及 75 份文档检查通过 | 忽略的个人规则不计入共享文档；不证明新宿主实际加载 |
| 结构审计 | 0 errors、180 项软提示；299 文件、46 目录、1949 个 Python 函数 | 只按新增文件和实际改善更新基线；未提高已有指标或阈值，新增软提示的保留理由见[共享实现审查](SHARED_NPU_IMPLEMENTATION.md#审查发现与处理) |
| 共享 NPU 实机验收 | pending | 真实四卡共享启动、驱动/容器兼容、功能和精度尚未执行；两次容量观察与5%预留不构成设备锁 |
| 设备映射实机验收 | pending | 下述续跑曾取得设备探针通过，但未形成完整有效部署交接；2、3号卡直接部署按用户要求省略探针，不作为映射链验收 |
| 不变边界 | 原版 install_evalscope.py、客户模板和三个交付 Schema 未改；git diff --check 通过 | 安装脚本的字节摘要见[安装契约](../skills/vllm-model-migration/references/evalscope-installation.md#原版脚本与来源) |
| 既有 GSM8K 本地加载 | datasets 4.8.4 下21组通过 | 真实公开准备 CLI、客户子集/limit归一化、评测配置及 sample_ids，真实 datasets 加载并比较样本；完整 EvalScope 适配器发现、原生 limit 消费和模型评分未运行 |
| 镜像、catalog 与预算入口 | 已有原服务器验证，范围见下文 | 复用既有环境；镜像只使用自有探测容器；45条样本长度及预算对照通过；未启动模型或评分 |
| 既有数据准备、预检与冻结 | 两个 C-Eval 科目、GSM8K 各 15 条原生加载通过；冲突与篡改反例均拒绝 | 此前真实 EvalScope 1.14.1；合成部署回执、不存在的模型端点；不证明本轮默认目录查找或联网下载已实测 |
| 退出容器替换与部署功能 | 原服务器新建及复用服务的文本/Chat/SSE通过 | 仅覆盖所述固定镜像和Qwen3.5-27B；不推导当前存活或其他组合通过 |
| 原生精度与完整实机验收 | 历史一项 C-Eval 子集有效；本次续跑仍 blocked | 本次三个子集尚未评分、三个JSON未导出；下述独立性能基线不替代完整交付 |
| 2、3号卡直接部署与性能基线 | 三类功能请求通过；一次16请求压测成功 | 由 Agent 直接启动并调用 EvalScope，未走完整 Skill 部署交接；候选服务已退出，优化效果未评估，见下节 |

近期修复的 RED-GREEN、定向测试和服务器证据分述如下；更早的职责与结构背景见[实现记录](CUSTOMER_WORKFLOW_IMPLEMENTATION.md)，旧版本计数不作为当前基准。共享依赖只绑定 Python/venv、CLI 和 EvalScope 版本，未冻结全部发行包；两端实际进程证据齐备后才能验收共用环境。

本仓尚无 CI、Ruff 复杂度规则、类型检查或自动依赖边界检查器。结构审计与当前回归各有明确覆盖范围，不代表完整静态分析或跨平台验收。

### 2026-11-03 Qwen3.5-27B 断点续跑与直接部署

本节记录同一会话的服务器运行，与上表离线代码验证分别判断。2026-11-03 20:26（Asia/Shanghai）只读收尾核对确认：客户流程仍为 `blocked`，当前候选容器已退出，服务端口不可达，三个交付 JSON 尚未发布。收尾仅读取状态、日志及既有产物并保存观察副本，没有新增推理、设备探针、压测或停服。

**任务与版本。** 沿用 `qwen35-27b-json-20261103b`，原任务 SHA256 为 `3d7229d889e2b3c1c9eb8b89716707982955beb7a0d8bbd38c479c4be26ed946`。任务为 Qwen/Qwen3.5-27B，允许池0–3，C-Eval accountant、advanced_mathematics和GSM8K default各最多15题；原任务与历史失败回执未覆盖。镜像继续复用 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，实际 ID `sha256:27d1146419e99981c0a676a3fff102d2119fa6ecf5ae00e5c83aab611f5b7733`；容器 vLLM 模块版本为0.20.2，发行包元数据为0.20.2+empty，vLLM-Ascend为0.20.2rc1，宿主 EvalScope为1.14.1。

收尾时的服务器资源与起点 `68c147a` 的本地资源进行了完整文件集合及 SHA256 比较：服务器329文件、本地331文件；服务器缺少 `verification/customer/npu_capacity.py` 和 `verification/devices/capacity_table.py`，另有10文件内容不同，涉及客户编译/执行/冻结、容量观察入口、verify输入校验及文档。此次实机记录只覆盖当时服务器上的资源，容量观察、提前预检及版本匹配的验证范围须按上述资源差异判断。

**Skill 续接与直接执行的边界。** 按授权精确停止四个仅有保活进程的占卡容器后，一次设备探针通过但注册目标版本不符；新建 `registration-check-02.json` 和 `agent-context-08.json` 将目标公共版本与迁移目标统一为0.20.2。随后尝试再次在设备阶段报 `aclInit failed: 500000`，注册步骤未执行，不能将“请求已修正”写成“注册复验通过”。1号卡上的另一个容器在停止前复核时已启动真实服务，故未停止。内核曾记录1号卡 `Conflict open udevid`；仅无计算进程或显存可用不能证明可被另一个容器使用，采样也不构成设备预约。

用户随后明确要求直接使用2、3号卡且不再执行探针。Agent 保留原 Skill blocked 回执，以原启动配方直接创建容器，未生成该载体的完整设备映射/有效环境交接，也未执行 verify review → execute finalize。直接功能及压测证据保持独立，不伪造 Skill completed 或导出 ready；当前 CLI 没有无需映射证据即可完成三文件交付的路径。

**已完成的基线。** TP=2、BF16、max_model_len=8558、gpu_memory_utilization=0.9、max_num_seqs=8、max_num_batched_tokens=8192，eager模式、禁用异步调度和前缀缓存，保留真实 argv 中的 profiler_config。基线容器 `c4619edd15c8…` 的text、chat、完整SSE均返回HTTP 200、答案42、输入26/输出3 token；首次text耗时91.3884秒，后两项约0.87秒，不能将首次耗时与预热后稳态混用。随后该自有容器已为候选测试停止并删除，日志及启动证据保留。

性能启动前公开 `check_evalscope_handoff.py` 返回ready，实际使用其绑定的宿主 EvalScope CLI/Python和环境。首轮perf因URL少`/v1`返回404，保留失败；修正为完整实际端点后，random数据、目标输入512 token、固定输出128 token、并发4、16正式请求、2预热、seed=42、流式完成一次基线。原生参数 `extra_args={}`，没有显式关闭thinking，不能把功能请求的enable_thinking=false归到压测条件。

| 基线指标 | 原生结果 |
| --- | ---: |
| 成功 / 失败请求 | 16 / 0 |
| 实际平均输入 / 输出 token | 512.1875 / 128 |
| 计时区间 | 175.2531 s |
| 输出吞吐 | 11.686 token/s |
| 平均请求延迟 | 33.9187 s |
| 平均 TTFT / TPOT | 2086.68 / 250.65 ms |

这是一组固定负载的单次测量；没有重复试验、GPU对比、性能目标或有效候选成绩，不得声称最优配置、提升比例或达标。

**候选与未完成项。** 候选仅移除 `--no-async-scheduling`，日志确认异步调度启用；容器 `090b9ee88f5d…` 在19:43:35报告 `VllmWorker-0 died unexpectedly`，继而 `Executor failed` / `EngineDeadError`，19:43:39退出。Docker记录ExitCode=0、OOMKilled=false，但服务失败且端口不可达；退出0不代表运行成功，日志不足以归因于异步调度或外部停止。候选无功能/性能结果，当前没有可用的本任务服务。三个子集仅完成准备/catalog并生成直接评测配置，尚无本次评分；历史其他运行的C-Eval分数不能移作本次结果。

**证据与续接位置。** 位于原服务器任务目录 `codex-vllm-qwen35-27b-opt-20261103`，以下路径相对其中的 `evidence/qwen35-27b-json-20261103b/`；task、context及新注册请求位于同级任务 `inputs/`。所有路径均是证据定位信息，不是自动执行指令。

| 证据 | 相对位置 |
| --- | --- |
| 最后客户回执 | `customer-workflow/attempts/cfd9c3f2e7894a81aba7a8c9f841112e/customer-manifest.json` |
| 直接启动及功能响应 | `direct-deploy-23.json`、`direct-functional-23.json` |
| 性能环境交接 | `evalscope-handoff/e5d56069640e4e5a91b040df53dd8830/handoff-check.json` |
| 成功基线、实际参数、逐请求数据库 | `performance/baseline-01/`，原生输出在其 `outputs/Qwen3.5-27B/parallel_4_number_16/` |
| 候选启动及收尾观察 | `direct-deploy-23-async.json`、`knowledge-closeout-20261103/runtime-observation.json`、同目录`candidate-service.log` |

收尾观察SHA256为 `3e066379003af8a39edd29220bacb5123d9be6ec845bfb54174763c6471be736`，候选日志SHA256为 `fb4d06785ed435825d4d566beac62e98b2f678a79d1177a947dd6df9da8eb109`。续接须先核对实时资源、保留不再探针的用户约束，并解决直接部署证据与现行三文件契约之间的缺口；不能将手写候选放入deliverables冒充正式发布，也不能静默重启整个客户任务。共用环境目前只证明本次性能侧采用绑定环境，精度侧尚未执行，完整两端共用验收仍pending。

### 2026-11-03 镜像来源转换与提前计划校验

主题提交 `8741940` 与最新容量观察 dev `ad25cdf` 集成后，363项回归通过，无跳过；业务代码自动合并，验证文档保留双方记录，容量流程测试新增预检先于观察的顺序断言。联合版本静态语法245 Python/42 JSON/2 shell、结构审计0 errors/174既有软提示，未运行真实部署。以下保留主题提交单独验证的证据。

方案：镜像观察分离为预检 sources 与容器 runtime_paths，原观察不修改；在准备模型可用后、功能输入观察/分配/容器替换前调用公开 precheck.py --plan。计划校验失败仅阻塞部署及依赖步骤，独立准备结果保留；不伪造模型配置把完整校验提前到准备之前，不将 not_run 当作静态支持通过。运行文件清单仍由既有 runtime.files 声明并在载体核验，runtime_paths 仅作来源映射证据。

职责与变更形状如下；没有新增生产模块、私有跨 Skill 导入或第三方依赖。

| 文件 | 所有者与职责 | 消费者/边界与依赖 | 增长与放置理由 |
| --- | --- | --- | --- |
| customer_workflow/compile/deployment.py | 客户编译器；来源字段投影及容器路径验证 | 私有编译入口；标准库及已有公开合同 | 126→158行，与已有预检生成同属一种职责 |
| customer_workflow/effects.py | 客户公开操作委托；提前调用预检计划并保存终态 | runner；仅通过固定公开CLI调用子Skill | 82→113行，未建立新的效果所有者 |
| customer_workflow/runner.py | 客户流程编排；调整检查顺序 | 已有编译及效果边界 | 253行不变，migrate复杂度7/分支5/语句30保持不变 |
| tests/vllm-model-migration/source_contract/ | 镜像观察到预检接口联通回归 | 合成Docker边界、实际编译器与公开计划CLI | 独立能力测试目录，不继续增长根级平铺测试文件 |

修改前结构审计0 errors/174 warnings。先用真实 image.inspect 输出结构（仅模拟Docker效果）经编译器调用公开 --plan，复现未知字段退出2；非法字段/路径和提前阻断用例同样先失败。修复后8项专项及349项全量回归通过，无跳过。另补续跑回归先复现成功计划残留旧失败诊断，再修复；取消和异常计划输出均保存非running终态。两项既有测试只隔离新增计划边界，原容器替换及主机身份断言保留。

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration/source_contract -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q
```

静态语法243 Python/42 JSON/2 shell通过；结构审计0 errors/174既有软提示，无新增提示、阈值或基线修改。新增source_projection复杂度7/分支5/语句17，runtime_source_path复杂度7/分支3/语句8，precheck_plan复杂度6/分支5/语句23；既有软提示所在函数未增长。未运行真实Docker、模型、NPU、完整精度或三JSON交付；公开计划只验证请求，不证明来源内容或部署可用。

### 2026-11-03 新部署消费最新容量观察

本修复主题提交基于 `5e280cc`；本地 dev 集成时保留已合入的 NPU 映射空白及版本比较修复，联合验证结果见上方当前基准。实施顺序为：先增加失败测试 → 新增确定性解析/证据绑定 → 改编排输入 → 保留创建前复核 → 验证公开入口及全量回归。旧 context 的 devices 不再参与新部署分配；首次及失败续跑必须本次观察，已成功部署不重复启动。

Change Shape Map（路径相对各所有者）：

| 文件/所有者 | 职责及消费者 | 边界/依赖 | 增长与放置 |
| --- | --- | --- | --- |
| verify `devices/capacity_table.py` | 910B HBM/进程表确定性解析，供容量观察消费 | 私有纯函数；标准库和共享 require | 新增独立解析职责，约75行，无运行效果 |
| verify `customer/npu_capacity.py` | 本次观察、证据绑定及容量委托，供公开 customer CLI 消费 | 私有；同任务设备解析、日志/证据与容量规划器 | 新增约55行，与主机效果同属 verify |
| verify `customer/inspection.py`、`cli.py` | 暴露可选容量模式及观察绑定 | 既有公开 CLI 加可选字段；原离线 allocate 兼容 | 小幅组装；不新增入口 |
| 总入口 `runner.py`、`compile/deployment.py`、`recovery.py` | 先观察后分配；动态状态不冻结 | 仅公开 CLI 和带摘要回执；无兄弟私有导入 | 既有职责内修改 |
| `tests/vllm-model-migration/devices/test_capacity.py` | 解析、公开操作、续跑与失败边界 | 模拟命令/主机；执行实际编译器和规划器 | 新增设备专项测试；不增加测试根平铺文件 |

失败边界：observe 产生完整设备、主机/时间/原文引用，失败仅阻塞分配、容器处理及依赖部署的后续项；allocate 消费本次回执，主机漂移、过期、证据变化或资源不足均 blocked，不清理容器或重试。创建前 existing available 检查仍独立执行。独立资产/数据准备保留，最终完整交付不会因局部成功报告 completed。

修改前 `runner.py::migrate` 复杂度7/分支5/语句30，修改后相同；`inspection.py::host` 从3/2/9到4/4/13；`recovery.py::freeze` 从3/1/5到3/1/6，参数数均未变化。新增解析函数最大复杂度9，不新增硬热点；原有174项软阈值告警未增加。新增文件按既有要求更新结构基线，不提高硬阈值。

RED：Python 3.12 下原实现先出现 allocation，缺少 observation 引用，动态 devices 仍被冻结；新增解析/观察接口缺失。初次误用本机 Python 3.9 的注解报错仅为解释器前提错误，不计入缺陷复现。GREEN：新增14项专项测试及独立基线全量348项均通过，无跳过；`python3.12 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q`；设备新测试覆盖旧空闲/新占用、显存下降、缺卡/未知表/非法单位、观察期间主机变化、原文/回执摘要变化、60秒过期及未来时间、公开 observe→allocate、失败续跑、旧冻结记录兼容、静态配方变化拒绝、容器创建前占用拦截。旧容器替换测试同步补齐公开观察会产生的回执。

另回放上次保存的实机 `npu-smi 25.5.1 info` 日志（SHA256 `471cdf9af234c2b7880a102f0d084ce1bd931fe53e886fabc1740c50863eadb9`），正确解析8张卡，原允许池0–3全部 occupied=true，原容量配方在分配阶段拒绝，不再选出1、2号卡。仅只读取得既有日志并本地回放，未部署新代码到服务器、未采集当前卡状态、未启动模型或进行精度/性能测试。采样与启动不是原子操作，本修复不提供设备预约或跨任务锁。

### 2026-11-03 vLLM local 版本匹配修复

当时的部署前检查移除运行版本的 `+` 后缀，导致目标与运行均为 `0.20.2+empty` 时误判不一致。11 月 3 日的修复让 verify-agent 沿用当时的迁移规则，按目标是否含 `+` 比较完整版本或公开版本。2026-11-30 已移除该目标比对，现行结果见 [vLLM 镜像实测版本与部署交接](#vllm-镜像实测版本与部署交接)。

当时新增的 4 项回归用 14 组版本关系验证了旧规则对不同公开版本、local 构建以及 rc/dev/post 与正式版本混用的拒绝行为。用例还覆盖版本缺失、空值或类型错误，最终载体版本或文件内容漂移，以及镜像探针保留 `0.20.2+empty`。每次比较保留原始请求及回执。旧代码上相同 `+empty` 和 `+vendor.1` 均误拒绝，同时复现空版本误通过、null版本抛出非预期异常；修复后定向25项、全量341项通过，无跳过。

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_customer_runtime.py' -v
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q
```

`inputs.py` 126→131行，函数复杂度5→9、分支4→7、语句12→16、参数2不变；测试文件386→474行，均未触发新软阈值。结构审计0 errors、174项既有软提示，未调整基线；现有 `receipt_fields` 的复杂度提示对应未修改函数。实际载体执行仅在外部执行边界模拟，镜像探针读取临时安装包元数据；本轮没有操作服务器镜像或容器、启动服务及重跑真实NPU验收，不代表部署或三个JSON交付已经完成。

### 2026-11-03 npu-smi 字段尾部空白修复

在 `5e280cc` 基线上，先增加真实 `npu-smi 25.5.1 info -m` 输出回放及空白变体回归，复现 MCU 名称尾部空格触发“首版只支持 Ascend 910B 整卡映射”：真实样本和6组空格/制表符、LF/CRLF组合均失败。随后仅在 verify-agent 的 `devices/inventory.py::mapping` 字段拆分后执行 `name.strip()`，MCU跳过及计算芯片校验消费同一规范化名称。

真实样本以转义字符串保存在 `devices/test_probe.py`，与服务器原始日志逐字节一致（1981字节，SHA256 `16edde1882d422ac2b89e9f5973c857adf33bc19a58a9007875348f2efe00bff`）。新增3项测试覆盖全部8张卡及进程映射、6组空白变体，并确认未知硬件、非法计算Chip/逻辑编号、重复映射和非MCU名称仍被拒绝。修复后设备专项37项、全量337项标准库回归通过，无跳过。

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration/devices -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -q
```

生产模块仍由 verify-agent 设备观察负责，无新增接口或依赖。`inventory.py` 46→47行，`mapping`复杂度8、分支3、参数1不变，语句16→17；测试文件109→159行。结构审计0 errors、174项既有软提示，无新增软提示或基线调整。该证据证明真实文本可解析及既有离线行为通过；本轮未启动模型、操作容器或重跑完整设备/精度验收，不能据此宣称服务器设备空闲或三个JSON已完成。

### 2026-11-03 GSM8K 本地子集布局兼容

新增检查在旧实现上复现派生 README 缺失、元数据无摘要保护，以及真实 datasets 加载 main 时的 `BuilderConfig 'main' not found. Available: ['default']`。修复后布局专项10项、全量334项标准库回归通过。默认目录专项原有目录清单断言同步包含派生 README，来源和客户路径绑定断言保留。

显式 SDK 检查使用5题合成 test 数据、独立 train/socratic 文件，在本机已有 datasets 4.8.4 上运行21组：三种 subset_list 写法分别组合 limit 缺失/null/-1/1/3/5/99。公开 prepare 生成目录，实际客户编译器生成选择、配置和 sample_ids；加载内容与原 test 文件逐条一致，每组子集写法的所选样本摘要一致，源目录字节保持不变。题数依次为5/5/5/1/3/5/5。

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration/evaluation -t tests/vllm-model-migration -p 'test_dataset_layout.py' -v
python3 -B tests/vllm-model-migration/evaluation/gsm8k_native_check.py --backend datasets
```

datasets 模式实际运行底层 loader，核对准备选择、最终 limit 参数和相同前缀；它不冒充原生评测器已经应用 limit。若已有 EvalScope 环境，可独立运行下列更完整检查，使用实际 adapter 发现、load_dataset 和本 Skill 的逐样本 verify；不安装缺失依赖、不下载、不推理。本轮本机没有 EvalScope 包，此模式未运行，不能写成全部原生预检已通过。

```bash
python3 -B tests/vllm-model-migration/evaluation/gsm8k_native_check.py --backend evalscope
```

### 2026-11-03 官方默认数据目录优先复用

先以新增回归复现 default_local 字段和 catalog 缺路径指引缺失，再实现来源选择；审查回归另复现默认位置为单个文件时误扫父目录其他文件，修正为保持原候选文件入口。最终19项专项及331项全量回归通过，无跳过。现行专项复跑使用 `python3 -B -m unittest discover -s tests/vllm-model-migration/evaluation -t tests/vllm-model-migration -p 'test_dataset_source_resolution.py' -v`。全量命令见下文路径兼容回归。

真实临时文件覆盖 C-Eval/GSM8K 默认目录读取、原数据不变、独立 EvalScope 布局和客户配置路径绑定；默认目录缺失时用合成 HTTPS 响应执行实际落盘、解压、内容核验，确认写入原请求路径。还覆盖已有请求路径优先、单文件候选、空目录/缺 split/坏格式/歧义/权限/链接错误、官方资料及数据在准备期间变化、下载失败与取消证据保留、输出边界、下载包摘要不可被本地复用绕过、plan 无读取/下载效果，以及 metadata_only 的缺路径提示。原生 catalog SDK 边界使用替身；未真实联网下载、安装依赖、调用原生评测 SDK、访问模型或操作设备。

### 2026-11-03 设备编号映射

客户选卡保持物理编号，最终载体通过 CANN 双向查询及进程索引查询生成、复验逻辑号。全设备 worker 观察、只读 inspect-devices、精度前后复核和有效环境导出贯通；原始请求保持不变。34项专项及312项全量回归通过，具体 RED-GREEN、结构审查与实机缺口见[实现记录](DEVICE_MAPPING_IMPLEMENTATION.md)。新建与 borrowed Docker、原生进程、接口缺失、越界/占用、PID/容器/宿主身份变化和证据篡改由模拟边界覆盖；没有在本轮执行实际服务器操作。

### 2026-11-03 数据准备与评测交接

新增20项回归，先复现目录整理、缺省路径绑定、预检入口、正式catalog和失败隔离缺失，再实现。最终全量278项通过，无跳过；静态语法、20个help、开发资源、文档和结构检查通过。取消回归复现预检中断后仍留下running回执，修复后KeyboardInterrupt/SystemExit均保存failed且所有精度结论保持not_evaluated。

在既有EvalScope 1.14.1、datasets 4.8.4环境使用独立包外副本，构造仅含原始CSV且无README的C-Eval来源，以及包含socratic文件的GSM8K来源。公开prepare自动生成独立布局，公开validator的preflight、绑定准备回执的catalog及正式probe冻结均通过。C-Eval CSV列显式保留字符串类型，并使用所选split的真实表头，防止SDK推断将id改为整数或为val补入不存在的explanation字段；真实原生核验曾暴露该差异，修复后没有放宽样本身份检查。

accountant、advanced_mathematics、GSM8K/default各选前15条；最大输入token分别为219、366、139。逐条原生样本内容、顺序、prompt与答案映射经原文件转换核对；preflight、正式catalog和冻结结果的样本身份相同。原配置省略local_path且字节不变，冻结配置明确绑定asset.path。另验证路径冲突、额外文件、README修改、CSV修改和旧回执摘要均在推理前拒绝；原始数据前后摘要不变。

部署回执为明确标记的测试夹具，端点不可用；没有访问模型服务、加载权重、安装依赖、操作NPU或评分。原生加载成功不证明真实精度结果或完整客户流程完成。客户入口的自动衔接与失败隔离由离线回归覆盖，既有三份交付JSON结构保持不变。

### 2026-11-01 镜像与原生目录兼容修复

本节记录从 `11145b209a85b1057548956336d45a97d8a052be` 开始、在 `codex/qwen35-e2e-probe-fixes` 开发期间取得的证据；提交及合入状态以 Git 为准。旧实现已由回归复现 editable 源码识别失败及 `DatasetDict` 的 `KeyError: 0`；修复后标准库回归 228 项通过，无跳过，静态语法 226 Python/42 JSON/2 shell、20 个 help 和 73 份文档检查通过。全套回归包含公开计划与中文/空格路径搬迁。结构审计 0 errors、166 项既有 warnings；基线登记新增测试并收紧 catalog 主函数指标，未调整阈值。

嵌入的镜像 `PROBE` 字符串不计入常规函数扫描，另行对其 AST 使用同一度量：`module_origin`、`editable_root`、`package_root` 复杂度分别为 9、13、8，均低于硬阈值 15。`editable_root` 超过软阈值 10，保留理由是其仅承担同一份标准来源元数据的解析与验证，17 条语句、6 个分支，无跨边界效果；本轮不为拆指标增加通用解析框架。catalog 主函数复杂度由 7 降为 5；生产逻辑仍只位于两个原模块。

原服务器使用逐项核对摘要与权限的完整 312 文件副本、新尝试目录及既有 EvalScope 1.14.1 环境：固定镜像 `sha256:27d1146419e99981c0a676a3fff102d2119fa6ecf5ae00e5c83aab611f5b7733` 的 image 公开入口返回 completed，识别 vLLM `0.20.2+empty` 与 vLLM-Ascend `0.20.2rc1`，源码快照摘要经预检消费者复核；自有探测容器已按精确身份删除，既有客户容器及旧失败回执保持不变。C-Eval 的 accountant、advanced_mathematics 及 GSM8K 的 default 均盘点 15 条，两个 catalog 入口完成，客户编译器接受其模型/选择/版本/顺序/数据摘要合同。

首轮仅解除两个兼容报错时，三个子集长度仍错误地记录为 2；当时只登记独立问题，未继续部署。其原因和当前行为见[架构中的长度核验](ARCHITECTURE.md#原生目录输入长度核验)，后续获准修复的证据见下节；旧结果不改写为通过。

### 2026-11-01 Tokenizer 长度与预算修复

开发期间在同一工作区继续最小修复，只新增 `catalog.tokens()` 的显式返回参数和非空整数列表校验。新增5项回归先在旧实现复现 3/17/5/9001 个 token 被数成 2、异常返回未拒绝等失败；修复后定向8项、全套233项均通过，无跳过。覆盖默认列表/默认字典、真实2个token、单段/多轮消息、thinking参数、非法输出、无截断、catalog最大值以及足额/不足额预算边界。静态语法、20个CLI help和搬迁回归通过；结构0 errors/166既有warnings，阈值未改。tokens复杂度4→8、分支4→5、语句6→9、参数仍3，低于软阈值，原模块责任未扩展。

服务器使用新完整资源副本与新尝试目录，未安装或改变依赖，EvalScope1.14.1、Transformers5.22.1、tokenizers0.23.3。公开catalog均completed；对每条所选样本显式请求字典输出，读取 `input_ids`，与显式列表输出及实际 `catalog.tokens()` 对照，45条内容与长度全部一致。首条accountant样本仍为142，三组最大值如下：

| 数据集/子集 | 样本数 | 最大输入 token |
| --- | --- | --- |
| C-Eval / accountant | 15 | 219 |
| C-Eval / advanced_mathematics | 15 | 366 |
| GSM8K / default | 15 | 139 |

两组新观察通过 `native_catalog()` 的模型、选择、版本、顺序及数据摘要核验；`context_tokens()` 返回366+8192=8558，与逐样本独立统计一致。以最大输入项调用实际 `evaluation_request()`，将容量设为8557时正确在编译精度请求前阻塞；离线回归另验证足额时继续委托请求生成。该边界检查使用合成容量值，不代表已启动8558上下文的服务或验证真实NPU容量。tokenizer文件和原始数据前后摘要一致，旧错误观察保留；未加载模型、执行评分、调优或导出三JSON。

### 2026-11-02 已退出同名容器自动替换

本节记录从本地 dev `11145b209a85b1057548956336d45a97d8a052be` 建立的 `codex/exited-container-replacement` 开发证据，包含上两节修复；提交及合入状态以 Git 为准。新增13项回归先复现旧实现缺少 consent 时阻塞，再验证自动退出路径、非退出状态保留授权、精确身份/名称/状态变化拒绝、删除失败不强删及成功后继续部署。定向31项、全套246项通过，无跳过；完整回归包括公开计划和中文/空格路径搬迁。

公开 customer.py 的实际子进程在临时 Docker 替身边界执行：确认 plan 无 Docker 效果、无 consent 删除已退出的完整 CID、回执 completed，再由实际 Docker 生命周期模块创建并启动同名新容器；同时验证删除前重启或原 CID 被另一同名容器替代时 blocked 且不强删。编排测试另核对替换失败时不进入部署。这些是离线契约与控制流证据，不是实际 Docker daemon、目标服务器或模型部署验收；本轮未操作真实客户容器、NPU 或模型。

静态语法226 Python/42 JSON/2 shell、20个CLI help、开发技能资源及73份文档检查、git diff --check 全部通过。结构审计0 errors/166项既有warnings；未改策略或阈值，更新测试指标并收紧 replace 的复杂度9→8、分支6→5、语句19→16。审查未发现待修问题；inspect 与 rm 之间没有原子锁，自动路径的非强制删除保护当前正在运行的容器，不承诺消除所有并发变化。完整部署、精度评分、性能调优及三个JSON仍须独立验收。

### 2026-11-02 功能输入模板与8192预算修复

本次基于dev的d4507aa实施；提交与集成状态以Git为准。新增12项回归先复现固定128截断、观察缺失、长度上界遗漏和辅助文件不在准备清单的问题，再验证原生渲染/无thinking开关/身份变化/文件新增/容量边界/完整结束与公开计划保护。全套258项通过，无跳过；228 Python、42 JSON、2 shell语法、20个CLI help及73份文档检查通过，完整回归包含搬迁与公开入口检查。结构0 errors、168 warnings（3项新增软提示、1项原编排软提示解除），未放宽阈值；职责与保留理由见实现记录。

原服务器固定镜像与Qwen3.5-27B，使用完整314文件资源副本和新的尝试目录。客户effects通过公开functional_inputs观察生成26token输入；精度输入最大仍为366，统一预算为8558。公开verify复用已核验身份的原服务，文本/Chat/SSE均返回42，实际输入26、输出3tokens，finish_reason=stop，SSE包含DONE和usage；expected_prompt_tokens与实际用量一致。Agent读取三项原始请求和完整响应后调用公开review，七类必需结论全部pass，success=true。没有降低完整结束标准，也没有把旧失败回执改写为通过。

随后通过原owned交接公开停止服务，新任务精确核对并替换已退出同名容器。完整客户入口的新建服务再次通过三项功能检查，结果同为42、26输入/3输出tokens、stop；独立review与execute finalize均通过，迁移阶段completed。功能验证同时覆盖复用服务和新建服务，后续精度、交付和性能仍分别判断。

续跑精度时，C-Eval accountant的15题全部完成，原生accuracy为0.9333，覆盖完整、截断0、evaluation_validity=pass。advanced_mathematics仅2题取得完整stop响应，第三题期间容器收到停止信号；Docker事件显示SIGTERM后20秒SIGKILL，退出137、OOMKilled=false。后续只读归因检查未找到请求与调用进程的关联记录，具体发起者仍无法确认；不将137直接解释为内存不足或归责于某个登录会话。该子集失败，GSM8K随后因同一服务已退出而未进入推理；客户结果blocked，未完成三个JSON导出或性能实验。另有只读性能交接预检确认：本次vLLM解释器在容器内，绑定的EvalScope在宿主机，现有性能Manager直接调用本地解释器，当前路径不能直接交接；本补丁未扩展该执行边界。上述运行中断与交接限制均独立于已通过的功能修复，保留原始证据，不自动重启或扩展源码修复。

首次观察中对辅助文件集合的处理已通过通用盘点修正；首次borrowed验证缺原启动日志引用，按原owned回执补齐后重跑。这两次记录均保留，不能将配方遗漏归为模型失败。功能修复已取得真实验证；后续完整客户精度、三文件导出和性能流程另记独立回执，不由本节功能结果推导成功。

## 路径兼容回归

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_*.py' -v
```

路径和公开入口回归使用标准库核对以下内容。上述全量发现命令还会运行任务质量对齐及运行时采集用例，CPU 张量用例使用 PyTorch。

- 布局索引中 14 个 Skill 的入口、共享 Schema、当前资源和实际摘要。根及子 Skill 的直属资源归属唯一。
- 无构建清单时可执行，PATH 为空时准备计划仍成功；不依赖 Git、插件构建或新增安装。
- 新增源码/参考文件自动纳入，内容变化更新实际摘要，删除非必需资源不留下旧名单；缺入口、Schema、固定配方或模板明确失败。
- 某任务入口缺失只阻塞该任务，独立数据任务仍完成；完整注册资源副本则要求全部声明入口齐备。
- 角色外输出和维护文件不复制；缓存/日志排除，未知类型、未知嵌套 Skill、链接、特殊文件及路径越界拒绝。
- 22 个公开入口均检查 `--help`。搬迁测试覆盖全部主入口的计划，以及辅助入口和客户模式的计划用例，包括不同工作目录、含中文或空格的路径和重命名后的总根。
- 全部主入口检查总根内 `scripts/`、`references/`、`assets/` 和 `skills/` 的写入保护，计划模式保持运行目录未创建。
- 两条注册复制链路使用相同集合，新增源码自动复制；复制期间源内容、目标内容或文件集合变化均拒绝，旧平铺资源仍可复制并核对。
- 本地合成 metadata 和 JSONL 数据走公开准备 CLI，核验当前资源证据；再次运行时保留旧回执原始字节，不重写历史。
- 容器注册由真实传输模块保存请求、静态资源及来源映射，接入真实迁移结果复用校验和导出 CLI，核对三份 JSON 内容、集合及 SHA256；原注册证据字节保持不变。
- 注册请求缺失、内容改变、容器/回执来源映射或公开计划不一致时拒绝续接和发布；静态资源目录中的旧位置副本不能绕过校验，同主机注册规范化仍兼容。
- 缺失、null、整数 -1 和空列表按各字段的契约处理。覆盖模型身份和名称、容器名、设备候选池、冻结记录、prompt 冲突、仓库顺序及网络失败分类。`accuracy.gpu_baselines: []` 触发与省略基线相同的选择逻辑。
- 普通精度测试核对指定子集前 N 条样本、原生子集发现、数据元文件排除、服务上下文及 8192 输出预算。任务质量复测按自己的原生配置核对样本范围和输出预算。
- 有效精度项复用、语义待复核时不重启服务、已退出同名容器自动精确替换及其他状态的授权身份绑定、三文件真实生成及联合校验、同级整体发布和失败不发布半套。

计划测试将静态模板复制到临时请求，只检查形状与路径边界；占位引用不作为可执行业务输入。实际准备测试使用临时合成内容，不下载模型或评测集。容器注册续接回归使用合成准备、部署和基线回执，只模拟 Docker 边界；文件校验、迁移复用和导出发布不打桩，三 JSON 的 ready 仅证明该合成链路通过。未操作真实容器、服务、NPU 或评测 SDK。POSIX 特殊文件回归当前可运行，其他系统会明确显示 skipped；本次没有跳过测试。取消/超时专项、完整编排协议、宿主发现、其他 Python/操作系统及目标环境另行验收。

仅复核容器注册续接与导出：

```bash
python3 -B -m unittest discover -s tests/vllm-model-migration -p 'test_container_registration_continuation.py' -v
```

## 静态语法检查

```bash
python3 -B - <<'PY'
import ast
import json
from pathlib import Path
import subprocess

root = Path('skills')
counts = {'python': 0, 'json': 0, 'shell': 0}
errors = []
for path in sorted(root.rglob('*')):
    if not path.is_file():
        continue
    try:
        if path.suffix == '.py':
            counts['python'] += 1
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        elif path.suffix == '.json':
            counts['json'] += 1
            json.loads(path.read_text(encoding='utf-8-sig'))
        elif path.suffix == '.sh':
            counts['shell'] += 1
            result = subprocess.run(['bash', '-n', str(path)], capture_output=True,
                                    text=True, timeout=15)
            if result.returncode:
                errors.append((str(path), 'bash -n', result.returncode))
    except (OSError, ValueError, SyntaxError, subprocess.SubprocessError) as error:
        errors.append((str(path), type(error).__name__))
print({'checked': counts, 'errors': errors})
raise SystemExit(bool(errors))
PY
```

该检查不会导入评测配置、SDK 或加载模型；Python 模板只计入结构行数，不能据此声称模板生成和运行已验证。

## 公开入口检查

先阅读新增入口的源码确认 `--help` 没有外部效果，再逐项枚举入口并记录返回码。搬迁回归同时覆盖移除 `PYTHONPATH` 后的运行环境。

```bash
python3 -B - <<'PY'
from pathlib import Path
import subprocess
import sys

failures = 0
total = 0
for skill in sorted(Path('skills').rglob('SKILL.md')):
    for entry in sorted((skill.parent / 'scripts').glob('*.py')):
        if entry.name in ('skill_paths.py', 'service_address.py', 'model_cache.py', 'evalscope_installation.py',
                          'device_contract.py', 'allocation_contract.py', 'device_evidence.py'):
            continue
        total += 1
        try:
            result = subprocess.run([sys.executable, '-B', str(entry.resolve()), '--help'],
                                    capture_output=True, text=True, timeout=15)
            failed = result.returncode != 0
            detail = result.stderr.strip().splitlines()
            print(skill.parent.name, entry.name, result.returncode,
                  detail[-1] if detail else 'help available')
        except (OSError, subprocess.SubprocessError) as error:
            failed = True
            print(skill.parent.name, entry.name, type(error).__name__)
        failures += int(failed)
print({'entries': total, 'failed': failures})
raise SystemExit(bool(failures))
PY
```

上述独立枚举用于快速检查原目录，完整路径回归由本页测试命令执行。真实业务输入必须替换示例路径、零摘要和负载；本次静态计划不作为目标环境验收，取消和超时已有定向回归，完整编排专项仍待验收。

## 开发技能资源检查

下面只读取本仓资源，检查快照集合、摘要、名称、当前 frontmatter、引用闭包及 4 个 Python、1 个 shell 支持脚本语法。静态文件集合使用 Git 的已跟踪及未忽略候选文件，避免把本地缓存算入快照；必需文件被错误忽略仍会报错。完整 frontmatter 语义仍需技能审查；本检查支持当前描述的单行和缩进块写法，不宣称通用 YAML 验证。清单记录原权限，跨主机只在 POSIX 上核对可执行位，不强制完整权限位相同。

```bash
python3 -B - <<'PY'
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

root = Path('.agents/skills')
manifest = json.loads(Path('.agents/skill-sources.json').read_text(encoding='utf-8'))
assert manifest['schema_version'] == 1
names = manifest['direct_skills'] + manifest['supporting_skills']
assert len(names) == len(set(names))
actual_skills = {path.parent.name for path in root.glob('*/SKILL.md')}
assert actual_skills == set(names), '技能集合不一致'
assert not any(path.is_symlink() for path in root.rglob('*')), '技能资源不能是个人目录链接'
expected = {row['path']: row for row in manifest['files']}
assert len(expected) == len(manifest['files']), '资源路径重复'
listing = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard',
                          '-z', '--', root.as_posix()], capture_output=True, check=True)
actual = {os.fsdecode(path) for path in listing.stdout.split(b'\0') if path}
assert actual == set(expected), '快照资源集合不一致'
scripts = {'python': 0, 'shell': 0}
for name, row in expected.items():
    path = Path(name)
    assert path.resolve().is_relative_to(root.resolve()), '资源越界'
    raw = path.read_bytes()
    assert len(raw) == row['size'], name
    assert hashlib.sha256(raw).hexdigest() == row['sha256'], name
    if os.name == 'posix':
        assert bool(stat.S_IMODE(path.stat().st_mode) & 0o111) == bool(int(row['mode'], 8) & 0o111), name
    if path.suffix == '.py':
        ast.parse(raw.decode('utf-8'), filename=name)
        scripts['python'] += 1
    elif path.suffix == '.sh':
        subprocess.run(['bash', '-n', str(path)], check=True, timeout=15)
        scripts['shell'] += 1
dependencies = manifest['skill_dependencies']
assert set(dependencies) == set(names)
for name in names:
    text = (root / name / 'SKILL.md').read_text(encoding='utf-8')
    header = re.match(r'^---\n(.*?)\n---', text, re.S)
    assert header, name
    fields = dict(re.findall(r'^(name|description): (.+)$', header.group(1), re.M))
    description = fields.get('description', '').strip()
    assert fields.get('name') == name and description, name
    if description in ('>', '>-', '|', '|-'):
        block = re.search(r'^description: [>|]-?\n((?:[ \t]+[^\n]*\n?)+)',
                          header.group(1), re.M)
        assert block and block.group(1).strip(), name
    assert set(dependencies[name]) <= set(names), name
    assert all(dependency in text for dependency in dependencies[name]), name
print({'skills': len(names), 'resources': len(actual), 'python_scripts': scripts['python'],
       'shell_scripts': scripts['shell'],
       'dependency_closure': 'complete'})
PY
```

本轮另在包含空格和中文路径的临时审计资源副本中，以 Python `-I -B -S` 隔离模式显式加入副本脚本目录后运行审计，并检查导入来自该副本或标准库；兼测无 `tomllib` 时的策略解析。结果证明不依赖作者的个人技能目录或 site-packages，不证明实际运行于 Python 3.10、Windows 或同事电脑。

## 治理文档检查

下面检查根 README、根规则、docs、业务及开发技能 Markdown 的相对链接、标题锚点及围栏，并解析结构配置和基线。仅检查链接存在性，不执行链接目标，也不输出文档正文。当前文档采用内联链接和普通标题；未来增加复杂 Markdown 写法时应相应调整检查。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path('.agents/skills/codebase-organization-guardrails/scripts').resolve()))
from source_shape_policy import load_policy
from source_shape_baseline import load_baseline

policy_path = Path('.codex/code-structure-policy.toml')
policy = load_policy(policy_path)
baseline = load_baseline(Path('.codex/code-structure-baseline.json'))
assert baseline is not None, '结构基线缺失'
assert baseline['policy_sha256'] == policy.digest, '策略与基线身份不一致'
errors = []
documents = [Path('README.md'), Path('AGENTS.md'), *sorted(Path('docs').glob('*.md')),
             *sorted(Path('.agents/skills').rglob('*.md')), *sorted(Path('skills').rglob('*.md'))]

def visible(text):
    return re.sub(r'^```[^\n]*\n.*?^```[ \t]*$', '', text, flags=re.M | re.S)

def anchors(path):
    text = visible(path.read_text(encoding='utf-8'))
    seen = {}
    result = set()
    for heading in re.findall(r'^#{1,6} +(.+)$', text, flags=re.M):
        slug = re.sub(r'[^\w\- ]', '', heading.strip().lower()).replace(' ', '-')
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        result.add(slug if count == 0 else f'{slug}-{count}')
    return result

for path in documents:
    text = path.read_text(encoding='utf-8')
    if any(line != line.rstrip() for line in text.splitlines()):
        errors.append((str(path), '尾随空白'))
    if len(re.findall(r'^```', text, flags=re.M)) % 2:
        errors.append((str(path), '未闭合代码围栏'))
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', visible(text)):
        parts = urlsplit(target)
        if parts.scheme or parts.netloc:
            continue
        resolved = (path.parent / unquote(parts.path)).resolve() if parts.path else path.resolve()
        if not resolved.exists():
            errors.append((str(path), target, '目标不存在'))
        elif parts.fragment and resolved.suffix == '.md':
            if unquote(parts.fragment) not in anchors(resolved):
                errors.append((str(path), target, '锚点不存在'))
print({'documents': len(documents), 'policy_version': 1,
       'baseline_files': len(baseline['metrics']['files']), 'errors': errors})
raise SystemExit(bool(errors))
PY
```

另行执行 Git 差异检查并分别记录退出码，不能用它的成功覆盖上一个文档检查的失败：

```bash
git diff --check
```

仍需人工核对规则无冲突、接口描述与源码相符、命令效果符合范围，以及 Git 审批没有被其他文档弱化。`git diff --check` 只覆盖 Git 所见差异；上面的文档检查也检查未跟踪新文档的尾随空白，内容仍需审查。

## 知识收尾盘点

运行仓库内只读脚本，输出文件路径、体量、规则候选及 Git/worktree 元数据，不输出文档正文：

```bash
bash .agents/skills/neat-freak/scripts/audit-inventory.sh .
```

脚本需要 Bash 和 find、awk、wc 等命令；Windows 原生 PowerShell 环境未验收，缺少工具时报告环境前置条件，不隐式安装。当前已核对正常盘点、中文/空格路径、有效与失效规则链接、无参数退出 64、目录不存在退出 66，以及盘点前后文件不变。该脚本不替代文档语义审查、运行态验证或删除授权。

## 结构审计与基线

工具由本仓 `.agents/skills/codebase-organization-guardrails/` 提供，直接使用相对仓库路径；来源和依赖见 [开发技能索引](DEVELOPMENT_SKILLS.md)。团队成员无需预装个人技能目录。缺文件时报告仓库副本不完整，不隐式安装或跳过质量规则。工具带 Python 3.10 的策略解析回退，不额外安装 TOML 依赖。

修改前后普通审计：

```bash
python3 -B .agents/skills/codebase-organization-guardrails/scripts/source_shape_audit.py \
  --repo-root . --policy .codex/code-structure-policy.toml \
  --baseline .codex/code-structure-baseline.json
```

退出 0 表示无阻塞发现，仍须审查 warnings；1 表示硬违规或应收紧基线，2 表示配置或输入错误。审计报告不证明依赖方向、语义内聚、行为正确或函数参数数。

首次初始化或已有改善后收紧基线使用以下**写入命令**，不得在普通验证中顺手执行。当前测试根 `tests/` 已登记。新增文件或度量改善时同步更新基线；刷新前先检查全部硬违规和基线退化，不得以写基线掩盖失败。

```bash
python3 -B .agents/skills/codebase-organization-guardrails/scripts/source_shape_audit.py \
  --repo-root . --policy .codex/code-structure-policy.toml \
  --baseline .codex/code-structure-baseline.json --write-baseline
```

生成后重新运行普通审计，并核对基线确实覆盖实际资源。禁止手工编辑指标或无批准上调硬热点；只有用户明确批准的例外才可以使用 `--approve-baseline-increase`，且需在 [代码质量](CODE_QUALITY.md) 记录依据。基线移除或政策豁免也不得成为绕过阈值的方法。

## 分层验收与交付

| 层次 | 相关改动需要的证据 |
| --- | --- |
| 规则与文档 | 链接、内容、命令、策略/基线及差异；按本次实际范围核验 |
| 离线业务 | 公开 CLI、输入/结果契约、路径搬迁与保护、失败隔离和取消；行为修改需重复验证 |
| 实际资产 | 本次来源、版本、文件/镜像身份及实际内容；不能用计划或下载退出码代替 |
| 部署功能 | 最终载体注册、真实权重、NPU worker、请求与输出、服务最终状态 |
| 原生精度 | 原配置、数据/样本选择、HTTP 与原生产物、指标/单位、有效性、可比性和目标结论 |
| 宿主调用 | 所选宿主实际发现、选择和调用，不从嵌套目录推断 |

单独的文档修改不能消除 CLI 故障；失败时保留原结果并继续独立检查。本次路径修复的 CLI 结论来自上面的实际回归。缺少实机环境明确标记未运行，不能写成通过或零项通过。

本轮及后续纯治理变更还要逐文件比对 `skills/` 的集合、SHA256 和权限，确认待提交内容已排除私有连接配置和真实凭据，并确认 main、dev 和远程跟踪引用没有被意外移动。提交前保留差异与检查结果，在获得 commit 授权前不提交；合并按第二次授权单独执行。规则加载的跨会话实际体验如未观察，应记为未验证，不用启动另一任务代替本轮验收。
