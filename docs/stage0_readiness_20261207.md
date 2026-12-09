# Stage 0 就绪审计（2026-12-07）

## 结论

D0 代码与目录已部署到辅机；静态、合成和远程只读自检通过。D0 已完成：modification 与 SSP micro dry-run 均在 RTX 5090 上真实收敛，独立 proof 均 PASS，主机已导入 2 包并标记 `proof_status=accepted`、`canonical_accepted=false`（非正式 stage）；重复提交返回 exit 75。S0 120 格 LR 校准运行中，已完成 13 格、0 失败；crispr 已完成格的 `best_val_metric` 均为有限 PRAUC，Full/LoRA 峰值显存分别约 1766.5/729.9 MB。低 LR 格按 bestval 协议训练至 20 epochs，未用固定步数截断。modification 首格 7 epochs 收敛，best validation AUC=0.591681，test AUC=0.592780，peak 1942.5 MB，wall 2085.1 s；第二个 modification LR 格已到 epoch 11，validation loss 继续下降。真实 crispr 结果的部分 LR 选择闭环已通过：4 个完整 key 均按 `best_val_metric` 最大化选出唯一 LR，36 个未完成 key 保持未选。proof 在后续训练期间按互斥规则推迟。

## 已核实事实

- 主服务器 `:29375`：RTX 5090 32,607 MiB，根盘余约 24 GB；承担 canonical/proof/最终同步，不承担重型训练。
- 辅服务器 `:29874`：RTX 5090 32,607 MiB，根盘余约 2.2 TB；承担训练、checkpoint 和 proof GPU 队列。
- 既有代码基线：`c694af098c8e552c08c2a6b6eb60bfe64322225c`。两台旧工作树均有未提交修改，因此新项目使用独立副本，未改动旧工作树。
- 独立 runner：`/home/cunyuliu/rna-resource-adaptation/code`，已打 ledger 路径隔离与 SSP `--out-suffix` 补丁；460 个可解析 job 的真实 run_id 对账零 mismatches。
- RNA-Sc loader：已建立 `/root/rna-sc/runs -> /teams/HoulabData_1788502323/liucunyu/rna-sc-p2/weights`。
- 四核心任务 random/family 数据齐全；n=1000/2000/3000 由 runner 按 seed 采样，actual_n 以结果文件为准。
- RiNALMo、RNA-FM、ERNIE-RNA、SpliceBERT 与 RNA-Sc-30M/100M/300M 权重路径已核实。
- 队列：808 格；S0=120 可派发，348 个 RNA-Sc 后续格为 `PENDING_S0`，S0 闭合前 fail-closed。合成 S0 闭环已验证：120 结果→40/40 LR key selected→808 格定稿→scheduler `n_jobs=808, n_invalid=0, pending=0`。两个 dry-run 已修正为小样本 bestval 协议（无 `--smoke`、无非法 `--n-test`），可产出 CONVERGED/best.ckpt 供 proof；主机将 dry-run proof 保留为非正式证据，`canonical_accepted=false`。强制 `CUDA_VISIBLE_DEVICES=""` 的完整 CLI 测试确认两条命令均能被真实 runner 接受，并在数据/模型加载前以 `CUDA_UNAVAILABLE_ABORT` 退出码 2 停止，无 CPU fallback。ledger 去重测试确认 running/done 状态重复 claim 均被拒绝；pending 竞态由 scheduler 的 RID flock 与 active-process 复检关闭。失败隔离测试确认三次科学失败才隔离，OOM/timeout/exit75 走 300/600/1200 秒资源冷却且不计三振；调度器不向其他项目 PID 发信号。
- 调度器：300 秒轮询、free≥gate+2048 MiB、单重任务、三振隔离、OOM 冷却、独立 ledger、不发送信号给其他项目。
- 同步：辅机只把 result/plateau/split_evidence/head.pt/job/log、proof 产物与 ledger slice 写入共享桥；best.ckpt 永不跨桥；主机 watcher 校验 SHA、5 GB 水位和 `_ra_` 项目后缀。首次桥/canonical 目录不存在时的水位 bug 已修复；临时跨机测试确认 PASS proof 包导入后 `canonical_accepted=true`、`proof_status=accepted`，测试包已删除。
- Proof：`proof/rra_proof.py` 已实现独立 test-only prediction proof（9/9 PASS）；`proof/rra_proof_watch.py` 已实现 proof 监督器（18/18 PASS）。训练 scheduler（67 项 PASS）与 proof watcher 通过共享 admission lock 和 180 秒 proof 活动心跳实现程序级互斥；临时真实进程测试确认 scheduler 会被新鲜 proof_active 阻止、proof watcher 会被新鲜 scheduler running 阻止，且无锁残留。crispr runner 的子采样后 overlap 断言已移到 `status=OK` 落盘之前，失败时写 INVALID，避免 proof 误接受。四任务 runner 的源码级 proof 契约对账通过：均写 bestval result 字段、恢复 best checkpoint、生成 OK split evidence；scheduler 写 job/log，proof 五件必需文件齐全。LR 选择器定向测试确认 AUC/Pearson r/F1/PR-AUC 四种 `best_val_metric` 均优先于 validation loss 并最大化，平局按 lower LR→earlier checkpoint。真实 GPU proof 待 dry-run 后执行；proof watcher 已在辅机 standby，与训练 scheduler 通过程序级互斥自动避让，dry-run 完成后自动接管；其 GPU margin 已与 scheduler 对齐，micro dry-run 使用 1800+512 MiB。双机每日状态脚本已部署并实跑 RC=0，五件日报齐全；实验前空状态不误报，损坏 JSON fail-closed。完整交付前审计通过：Git 工作树干净且无密钥；808/dry-run 队列校验通过；scheduler 67、proof 9、proof watcher 18、sync 12、primary 17、daily 12 项自测全部通过。双机共享桥路径一致，`sync_report.json` 两侧 SHA-256 均为 `5a40b20d…`，主机 canonical watcher 正常。本地与辅机 15 个关键文件（队列、scheduler、proof、sync、日报、四任务 runner）SHA-256 全部逐一一致，无漏部署。预注册一致性审计通过：冻结 SHA、tuned LR SHA、808 阶段计数、任务/split/seed/预算、策略、LR 网格、near-match、bootstrap、32 单元多重比较与双机角色全部匹配。四核心任务数据 manifest 已生成：random/family 树 SHA 与逐文件 SHA 齐全，secondary-structure 覆盖 15,691 个文件、约 3.10 GB。9 个核心模型 checkpoint 的 SHA-256、实体大小与许可证备注已固化到 `data/core_model_manifest_20261207.json`。
- Git：本地/主机 `main` 提交 `0cdf5ab`；辅机精简分支 `secondary-20261207` 提交 `c52801e`，均未包含密码、checkpoint、预测 NPZ 或运行日志。

## 风险与阻塞

1. **GPU 门控**：正式小模型门限已按实测校准为 4 GB（margin 2 GB），中/大模型保持 12/20 GB；D0 micro 档为 gate 1800 MB + margin 512 MB。不得抢占 RARESeq/EFG/RNA-Sc。
2. **公开 release 许可证**：bpRNA、Optimus/GEO、MultiRM、DeepCRISPR 上游条款未清障；此外 multimolecule 端口（含 RiNALMo/RNA-FM/SpliceBERT/ERNIE-RNA）为 AGPL-3.0，公开微调权重可能触发对应源码与训练数据义务。内部训练可用，公开 release 仍阻塞。
3. **S0 validation 信号已补齐**：四个 runner 已在 best-validation checkpoint 上记录 `best_val_metric` 及任务指标名/epoch/source；LR 选择器优先最大化该验证任务指标，validation loss 仅作收敛与后备信号。modification micro dry-run 已确认 `best_val_metric`、epoch、source 与 CUDA runtime 字段真实落盘。
4. **共享盘**：`/teams` 余约 139 GB，禁止新 bulk checkpoint；只允许小文件 bridge。存储审计确认辅机项目 48 KB、共享桥仅报告文件、主机 canonical 3.9 MB，均无 checkpoint/NPZ 残留。
5. **SSH 稳定性**：辅机短时间多连接会触发限流；部署与监控尽量串行。

## 下一步

1. S0 120 格运行中；监控 30M/100M 的 4GB 门限与 300M 的 20GB 门限。
2. S0 闭合后运行 validation-only LR 选择器，生成 40 key 的 LR 表。
3. 用 LR 表定稿 348 个 pending job，再启动 S1/S2。

## 2026-12-09 运维干预记录

- 发现 SSP 格 `...secondarystructure_full_s17_family_lr1e-05...` 第一次尝试在 21600s 护栏处被 RC=124 杀死（已 STOP 但未写 result）；实测 100M Full SSP 约 1300–1400s/epoch，17 epochs 必然超 6h。
- 修复：`cell_timeout_seconds` 对所有 SSP 格一律 86400s（原仅 n_train>=8000）；自测 74 项 PASS（新增 n_train=1000 断言）。属基础设施护栏校准，不改预注册科学协议；见 `docs/amendment_20261209_ssp_timeout.md`。
- 处置：SIGTERM 旧 worker 与注定超时的第二次尝试（仅本项目进程），ledger 该 RID 重置 pending 并注明原因，09:15Z 以相同队列/参数重启 worker，新尝试 `timeout_seconds=86400` 已确认。
- 截至 09:15Z：S0 38/120 done 全部 CONVERGED，0 失败，无隔离。

## 2026-12-09 并行操作者 A1 变更共存审计

- 约 09:46–09:54Z 另一操作会话在辅机应用 amendment A1（`scheduler/patch_a1_is_heavy.py`）：
  `is_heavy` 由"非 LoRA 即重型"改为按门限（gate_mb>=12000）判定，小门限 Full 格纳入
  sum-of-gates 共享；并部署 `rra_supervisor_wc.sh`（3 worker、poll 30s、完整 808 队列）。
- 本会话审计结论：与预注册兼容，予以保留，不回滚。
  - 本会话的 SSP 86400s timeout 修复在 A1 版本中完整保留；辅机/本地 selftest 均 75 项 PASS。
  - 阶段依赖 fail-closed 不变：S1/S2/S4 依赖 S0 全闭合，S3 依赖 S1+S2，S5/S6 依赖 S1；
    348 个 PENDING_S0 格仍 invalid（discover n_jobs=460, n_invalid=348）。
  - S6 受控计时格全部 gate=20000 → heavy → 仅在无本项目/外部训练活动时独占 admission，
    低争用条件由构造保证。
  - 显存安全不变：fail-closed nvidia-smi + 2048MiB margin + admission flock 5s 复检 + RID flock；
    实测 3 个 SSP 格并发（各约 3.2GB），第 4 格被 insufficient_free_memory 正确拒绝。
  - 队列执行顺序为 load_queue 按 (priority, gate_mb, run_id) 排序，30M 格可达、无遗漏。
- 代码已回同步本地并推送：scheduler SHA-256 `951419c2…`（双机一致）。
- 注意：辅机现由 `rra_supervisor_wc.sh` 管理 worker；本会话不再单独启动 worker，避免双管理。
