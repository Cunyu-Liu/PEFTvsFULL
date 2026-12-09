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