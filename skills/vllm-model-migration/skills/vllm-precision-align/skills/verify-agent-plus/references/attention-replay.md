# Qwen3-14B 定点 attention 实机验收

使用官方 Qwen3-14B 全尺寸权重、未量化 BF16、单卡、同步 Eager 和单请求。通过 verify-agent 准备并保留带有新版 worker 采集适配器的自有部署，在 vLLM 启动参数中关闭前缀复用。运行前核对部署回执记录的实际设备、模型文件、CPU 内存、显存和证据目录可用空间。worker 环境需要 msProbe 和提供 `MemoryWatchpoint` 的 MindIE Debugger，执行比较的环境需要 CPU PyTorch。专项在每个实际前向内临时挂接写缓存算子，`worker_capture.decode_cache` 可用于独立的通用缓存调试，此专项直接安装自己的有限观察窗口。

控制机使用带 CPU PyTorch 和 Docker CLI 的解释器。Docker worker 镜像内须能从 `mindie_debugger.precision` 导入 `MemoryWatchpoint`。自有部署可[自动补装并复验调试工具](../../../../vllm-migration-execute/skills/verify-agent/references/contract.md#调试依赖自动准备)。部署复验成功后仍需核对本专项的真实写挂点。复现历史适配环境时使用上游提交 `831e03d64de24bda35a90f88e7b7dc8fe531e014`（Python 3.11+）。从该提交构建 wheel，记录 SHA256，在固定基础镜像的派生镜像中用 worker 解释器执行 `python -m pip install --no-index --no-deps <wheel路径>`，通过 verify-agent 重新部署并记录新镜像 ID。专项在第一条推理请求之前执行 `capture-session check` 的 `attention_replay` 检查。旧 worker、缺包或缺少某层写入挂点时返回 `status=blocked` 和退出码 3。预检后的实际写入以封存回执为准。

在部署控制机创建包外请求 JSON。`deployment` 引用通过功能核验并保留服务的 verify-agent 报告或其复核报告，摘要填写实际文件的 SHA256。`prompt` 支持文本或非空的整数 token ID 列表。`output_index` 从 0 开始，1 表示生成第二个输出 token 的前向。

```json
{
  "deployment": {"path": "/data/evidence/deployment-report.json", "sha256": "<实际 SHA256>"},
  "prompt": "请用一句话说明北京的位置。",
  "output_index": 0
}
```

```bash
python3 "$MIGRATION_SKILL_ROOT/skills/vllm-precision-align/skills/verify-agent-plus/scripts/validator.py" \
  --action attention-replay --request "$REQUEST" --work-root "$WORK_ROOT" --run-id "$RUN_ID"
```

先用短 prompt 取得从位置 0 开始的完整 prefill。检查 `module-report.json` 的 `layers[].cache.page_size`，用同一模型的有效 token ID 构造长度大于该页大小的固定 prompt，另建请求将 `output_index` 设为 1。这样在生成第二个 token 时可以核对至少两页真实历史；实际页数见 `layers[].cache.history_pages`。两次运行各有独立目录。指定 `--plan` 只核对输入形状和输出路径。

对于过去的逻辑位置 `i`，该层的页表给出物理页 `blocks[i // page_size]`，页内偏移是 `i % page_size`。采集器按实际缓存布局读取这些行，再按 token 顺序保存成 `[历史长度, 8, 128]` 的 BF16 张量。历史 K 已经经过 K 归一化和 RoPE，CPU 直接使用。当前步的 K/V 来自当前调用，拼接一次。40 个查询头按组共享 8 个 KV 头，每组 5 个查询头。FP8 缓存还需采集实际编码和量化尺度，本入口的验收范围为 BF16。

专项预检通过后，按顺序发送对照和观测两次贪心请求。第一次取得关闭专项观测时的输入和输出 ID；第二次绑定租约与真实前端 trace。worker 从第一个 prefill 开始，按写算子实收槽号记录实际 K/V 的写后值、层、位置和前向；msProbe 仅在目标前向记录 attention 调用及其子模块。CPU 用目标层入口读取的历史和本步输入执行内层 GQA，以及带投影、Q/K 归一化和 RoPE 的整个 Qwen3Attention。客户首差入口和独立专项分别保留各自的证据来源。

- 运行 `validator.py` 后，`attention-replay-result.json` 的 `control` 引用对照请求与响应，打开 `receipt` 引用的封存回执可从 `http` 找到开启观测的请求与响应。实际执行时，`tokens_match=true` 且模块报告为 `aligned` 才返回 `status=passed`、退出码 0。若报告为 `complete=true`、`result=mismatch`，表示已完成比较并发现超差，validator 返回 `status=failed`、退出码 1。预检阻断返回 3。使用 `--plan` 时返回 `not_run`。
- `module-report.json` 的 `cache.key/value` 比较该层历史原始字节，`current_write` 另核对本次写入。发生数值差异时，`first_position` 给出逻辑位置。`inner_attention` 与 `qwen3_attention` 分别列出数值误差、超限比例、首个超限坐标和实际容差。
- 缺观测点、缺文件、重复位置和槽位冲突均有原因。缓存有缺口时，仍处理具有完整实参的 CPU 模块。BF16 比较使用既有策略的 `atol=1e-5` 和 `rtol=0.016`。
- 离线复核使用比较 Skill 的 `compare.py --action attention-replay --request "$COMPARE_REQUEST" --output "$NEW_REPORT"`。运行目录中的 `compare-request.json` 已引用该次封存回执。保留部署回执和包外产物原路径及原字节。此命令退出码 0 表示已写出报告。报告的 `result` 为 `aligned` 表示完整且对齐，为 `mismatch` 表示已发现 K/V 字节差异或模块输出差异，为 `incomplete` 表示证据不足且尚无已证实的差异。出现 `mismatch` 时仍需查看 `complete` 和 `uncovered` 了解覆盖缺口。

写入适配参考 [vLLM-Ascend v0.30.0 的缓存写入](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/attention/attention_v1.py#L1147-L1204)。独立摘要使用 [MindIE Debugger 的 MemoryWatchpoint](https://github.com/mindie-agent/debugger/blob/831e03d64de24bda35a90f88e7b7dc8fe531e014/mindie_debugger/precision/npu_watch.py#L562)。
