# Amendment 2026-12-10：显存占满并发校准（用户指示「保持每个服务器显存占满」）

## 触发

- 用户指示保持每台服务器显存占满、GPU 利用率最高。
- 诊断：主机 300M 格 gate=20000 ≥ HEAVY_GATE_MB(12000) → heavy 独占 → 单 worker 串行，
  仅用约 6 GB、闲置约 26 GB。辅机小模型 gate=4000 相对实测峰值（SSP 2358 MiB）偏保守，并发受限。

## 实测峰值依据（主机 300M 已闭合格）

- RNA-Sc-300M Full：crispr 5782 MiB、modification 5783 MiB（max ≈ 5.8 GB）。
- RNA-Sc-300M LoRA：crispr 2347 MiB（SSP smoke 2348 MiB，max ≈ 2.3 GB）。
- RNA-Sc-300M Full SSP 峰值尚未实测（pairalign 最重），暂保留 gate 20000 heavy 独占，待首格实测后再校准。

## 校准（执行参数，不改科学协议）

- 主机 `queue/s0_300m_primary_jobs_20261209.json`：
  Full crispr/modification/mrl gate 20000→**6400**（≈1.1× 实测 5783 MiB，<12000 → small 可共享）；
  LoRA 全任务 gate→**2600**（≈1.1× 2348 MiB）；Full SSP 暂留 20000。
- 主机增派 worker-id 1、2（共 3 worker，poll 300，max-cells 48），共享 admission/RID flock；
  单 worker 串行改为多 worker 并发，sum-of-gates + 2048 MiB margin 防 OOM。
- 辅机 `queue/jobs_20261207.json`：小模型（30M/100M/micro）gate 4000→**3000**（296 格，≈1.27× SSP 2358）；
  RNA-Sc-300M 同主机口径（Full 非 SSP 6400、LoRA 2600、Full SSP 20000，169 格）。
  备份 `*.bak_pre_concurrency*`。RiNALMo-650M / mega / RNA-FM / ERNIE gate 不变。

## 安全边界

- **gate ≥ 实测峰值即可安全**：sum-of-gates 准入要求 free ≥ Σgate + 2048 MiB margin，
  而 Σgate ≥ Σpeak，故实际峰值之和 ≤ free − 2048，恒留 2048 MiB 余量，无需 2× 冗余。
  Full 6400 > 5783、LoRA 2600 > 2348、小模型 3000 > 2358，均高于实测峰值。
- Full SSP 300M 未实测前保持 heavy 独占，杜绝 pairalign 峰值不确定导致 OOM。
- 若任一格实测峰值超过其 gate，立即暂停该格并重新评估（三振隔离保留）。

## 并行操作者协调

- 辅机 scheduler 由并行操作者迭代至 A3（SHA `76e875e3…`，含 proof_drain 机制）；本会话不改辅机 scheduler，
  仅校准队列 gate。辅机 S0 队列被操作者 restore 回 120 格（含 300M）；本会话以「主机 done 300M result
  回灌辅机 artifacts（resolve_result_path 命中即 cell_done 跳过）+ canonical 按 RID 去重」防重复，
  不再强行从辅机队列删除 300M（尊重操作者 S0 闭合校验需要全 120 格）。
- 主机 scheduler 保持 `951419c2…`（SSP 86400s + A1 gate-based heavy）。

## 验证

- 主机 3 worker 并发，GPU used 由约 6 GB 升至约 17.6 GB（2 格并发 + 外部），随细胞完成继续填充。
- 辅机 proof_drain 期间短暂让位 proof（GPU 预测亦用 GPU），drain 完成后自动恢复训练。

## 补充（2026-12-10T04:00Z）：综合峰值 gate 映射 + proof_drain 放宽（用户「显存占满」）

- 全模型实测峰值（max）：30M Full 1547、100M Full 2359/LoRA 1401、300M Full 5838（**SSP 亦 5838，与非 SSP 同**）/LoRA 2543、mega LoRA 1916、650M LoRA 5062、RNA-FM LoRA 1044。
- gate 统一设为 ≈峰值×1.1（margin 2048 保证余量）：30M 1700/1200、100M 2600/1600、300M 6400/2800、micro 2000/1200、mega 3800/2100、650M Full 15000(heavy)/LoRA 5600、RNA-FM 12000/1200、ERNIE 12000/6000。300M Full SSP 不再单独 heavy（6400 small），彻底消除 Full SSP 饥饿。双机队列各 784 格更新，生成器同步部署双机保持持久。主机增派 worker 7-9（共 9）。
- **proof_drain 放宽（辅机 A2 常量校准）**：原 PROOF_DRAIN_ENTER=8/EXIT=2 导致 S1 细胞快速完成→backlog≥8 频繁触发 drain→训练整体暂停→GPU 空闲（实测跌到 5.5GB）。改为 ENTER=40/EXIT=8：训练持续填充显存，proof 经 admission 的 proof_gate 与小模型训练共享显存逐步补证（proof 单格约 1-2min，远快于训练单格 10-60min，backlog 不会失控）。selftest 77 PASS，备份 `rra_scheduler.py.bak_pre_drainfill_20261210`，wc supervisor 重启加载新常量（训练细胞独立会话存活）。

- 现象：S0 卡在 110/120，4 个未完成 key 全为 300M Full SSP。原 Full SSP gate=20000 ≥ HEAVY_GATE_MB → heavy 独占，
  而 LoRA SSP（gate 2600 small）持续并发占满 → heavy_slot_busy → Full SSP 永远无法准入（工作保守调度下的 heavy 饥饿）。
- 实测依据：300M LoRA SSP 峰值 2542.8 MiB（3 格一致）；300M Full crispr 5783、100M Full SSP 2358（SSP≈1.33×crispr）
  → 300M Full SSP 估计峰值 ≈ 5783×1.33 ≈ 7.7 GB。
- 修复：Full SSP 300M gate 20000→**11000**（<12000 → small 可共享，>估计峰值 7.7 GB + 2048 margin），
  主机 6 格、辅机 13 格。按 (priority,gate,run_id) 排序 LoRA(2600) 先于 Full(11000)，LoRA 排空后 Full SSP 即并发准入，
  不再饥饿。首格跑完实测峰值若 >11000 则暂停重评（三振隔离保留）。## 补充（2026-12-10T06:00Z）：canonical 同步管线修复

- 现象：canonical 卡在 192（S1 已 200+ done），主机 canonical watcher 崩溃于 `FileNotFoundError`
  （bridge 包 manifest 引用的 result.json/plateau.json 缺失，sha256_file 未容错→整个 watcher 崩溃），主机 sync 亦停。
- 修复：部署本地稳健版 `sync/rra_sync.py` + `sync/rra_primary_watch.py`（selftest 含 incomplete_package_ignored /
  corrupt_package_rejected_canonical_intact / missing_required_file_skipped 全 PASS）到双机；verify_package 对缺失文件
  记 errors 拒绝该包并继续，import_package 包 try/except，单坏包不再崩溃整个 watcher。重启双机 sync + 主机 watcher。
- 效果：watcher 存活，canonical 192→263 持续累积（S0 120 全、S1 131 同步中），坏包由辅机 sync 重推修复。
## 补充（2026-12-10T12:20Z）：S1–S6 奇偶分区消除双机重复训练

- 问题：双机均跑全 808 队列，S1 产生大量重复格（ledger 主 127+辅 190=317，canonical 唯一仅 189，约 40% 算力浪费），唯一进度被拖慢（~8/h）。
- 修复：按 run_id SHA256 奇偶分区 S1–S6（S0 已闭合保留全量）。主机 parity 0、辅机 parity 1，两机队列不相交。脚本 `scripts/partition_s1_parity_20261210.py`（备份 `*.bak_pre_parity_partition`）。
- 辅机已应用（parity 1，保留 458/808：S1 142/S2 41/S3 58/S4 34/S5 52/S6 11）。主机 parity 0 已应用（2026-12-10T12:54Z，保留 470/808：S1 146/S2 39/S3 70/S4 38/S5 44/S6 13）。两机 S1 146+142=288、S2 39+41=80、S3 128、S4 72、S5 96、S6 24 完整不相交，重复训练消除。
- 阶段依赖说明：分区后各节点 stage dep 按本节点队列判定；下游 S3/S5/S6 格为独立细胞，canonical 仍按 RID 去重保全量正确性。

## 补充（2026-12-11）：S1 优先级提升消除 S2 优先级反转

- 现象：S1 canonical 唯一进度停滞 198/288 约 3h。诊断：S1 与 S2 同 priority=2，按 (priority,gate,run_id) 排序时 S1 高 gate 格（650M LoRA 5600）排在 S2 小 gate 全量参考格之后，被 S2（80 格慢速全量）持续占满 GPU 而饿死。
- 修复：S1 priority 2→1（先于 S2），双机队列各 146/142 格更新。S1 核心结果先闭合，S2 参考随后。worker 每轮重载队列即生效。

## 补充（2026-12-11）：S2 改为依赖 S1，解除 S1 显存 reservation 饿死

- 现象：S1 canonical 停滞 198/288 约 5.5h，18 worker + priority 1 仍 0 S1 运行。诊断：worker waiting=insufficient_free_memory——12+ 个 S2 全量格（n=20000）的 gate reservation 之和（~31GB）超过空闲，sum-of-gates 准入把 S1 挡死（实际 GPU 仅用 18GB，reservation 过保守）。priority 排序无法抢占已运行 S2 的 reservation。
- 修复：S2 depends_on 由 ["S0"] 改为 ["S1"]（双机 39/41 格），停止新 S2 准入直到 S1 闭合；在跑 S2 格自然结束后 reservation 释放，S1（priority 1）即准入。S1 核心前沿先闭合，S2 参考随后。这是调度顺序调整，不改科学协议/估计目标（S2 参考仍同口径）。
- 辅机 wc worker 扩至 18（GPU 有余量），S1 与收尾 S2 并行。

## 补充（2026-12-12）：S6 受控计时优先级提升 + OOM 记录

- S6 受控计时格（650M/300M，heavy exclusive）长期 0 闭合：诊断发现 12-11 一格 S6 因 GPU 被 S2/外部占满（free 8MiB）CUDA OOM（RC=1，资源冷却非科学失败）；且 S6 原 priority=5 最低，heavy 独占需 active==0，被持续运行的 S2 小格挡死（heavy 饥饿）。
- 修复：S6 priority 5→1（双机 13/11 格），GPU 空闲窗口时 S6 优先准入。S6 受控计时按预注册必须低争用独占，与「显存占满」在非 S6 阶段适用、S6 窗口有意低争用不冲突。
- S6 需待 S2 排空/外部安静获得独占窗口；priority 1 确保窗口出现时 S6 先跑。

## 补充（2026-12-13）：S2 全量参考格超时修复

- 现象：S2 长期停滞 40/80，诊断发现 S2 全量格（n=20000、30 epochs、约 10h）用默认 21600s（6h）超时，epoch 6 即 RC=124 被杀、反复重试（timeout_resource_cooldown 多次）。与早前 SSP S0 超时同类。
- 修复：cell_timeout_seconds 增 `n_train>=8000 → 86400`（全量参考格，不限 SSP）。主机 selftest 76 PASS、辅机 77 PASS，双机部署+重启 worker（主机 8、辅机 18）。备份 rra_scheduler.py.bak_pre_s2timeout_20261213。
- 在跑 S2 格（旧 21600 wrapper）超时后由新 worker 以 86400 重新认领；新认领直接 86400。
