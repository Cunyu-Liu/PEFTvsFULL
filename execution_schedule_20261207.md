# 双机预算与并行排期（2026-12-07）

> 依据：`preregistration_20261207.json`、`server_inventory_20261207.json`、`queue_plan_20261207.csv`。  
> 原则：辅机训练、主机 canonical/proof；不抢占其他项目；共享盘不写新 bulk artifact。

## 1. 总预算

| 项目 | 估计 |
|---|---:|
| 训练 jobs | 808 |
| GPU-hours（中位情形） | 约 341 |
| GPU-hours（保守情形） | 约 680 |
| 双机日历时间 | 10–21 天 |
| checkpoint 存储 | 400–900 GB |
| 新 artifact 主存储 | 辅机 `/root/rna_resource_adaptation` |
| canonical/proof 存储 | 主机 `/home/cunyuliu/rna-resource-adaptation` |

预算来自既有 tuned runs 的 wall-time 分布：大多数任务单格 0.2–0.9 小时，secondary-structure 与 spliceai 更慢；本预注册已排除 spliceai 主任务，降低长尾成本。

## 2. 阶段排期

| 阶段 | 内容 | Jobs | 依赖 | 预计窗口 |
|---|---|---:|---|---|
| D0 | 部署、路径 symlink、dry-run、proof pipeline | — | 无 | 第 0 天 |
| S0 | RNA-Sc LR 校准 | 120 | D0 | 第 1–3 天 |
| S1 | C1–C4 核心标签曲线 | 288 | S0 | 第 3–10 天 |
| S2 | RNA-Sc 全量参考 | 80 | S0 | 第 3–6 天 |
| S3 | 两额外种子确认 | 128 | S1+S2 | 第 10–13 天 |
| S4 | RNA-FM/ERNIE 外部验证 | 72 | S0 | 第 8–12 天 |
| S5 | 同尺度机制子集 | 96 | S1 | 第 12–16 天 |
| S6 | 受控计时子集 | 24 | S1 | 第 16–18 天 |
| P0 | proof、canonical 分析、同步、图表 | — | 各阶段持续 | 第 1–21 天 |

S1 与 S2 可在辅机队列中交替执行；S4 与 S1 共享 GPU，但优先级较低。主机不跑重型训练，只做 proof、分析和最终打包。

## 3. 显存门控与并行

| 模型组 | 门控空闲显存 |
|---|---:|
| RNA-Sc-30M/100M、RiNALMo-micro | 8,000 MiB |
| RiNALMo-mega、RNA-FM、ERNIE-RNA | 12,000 MiB |
| RNA-Sc-300M、RiNALMo-650M | 20,000 MiB |

- 每 300 秒检查一次空闲显存，不抢占。
- 单 GPU 同一时刻只跑一个重型任务。
- 只有当空闲显存超过多个任务门控之和时，小任务才可并行。
- Full-FT 与大模型 LoRA 分队列，避免相互 OOM。
- 连续 3 次失败自动隔离该 run，保留日志，不重复盲目提交。

## 4. 存储与同步

- 辅机根盘：完整 checkpoint、日志、机制探针、临时结果。
- 主机：canonical JSON/CSV、proof、图件、入选 checkpoint。
- 每完成一个 stage：rsync 到主机，生成文件清单与 SHA-256。
- 共享 `/teams` 仅约 144GB 余量，禁止新 bulk artifact。
- checkpoint 保留 bestval + 最终 epoch；中间 epoch 在 proof 通过后删除。

## 5. 失败与恢复

- OOM：降低 batch 或提高门控，记录 amendment；不得静默改变主协议。
- 数据缺失：保留 NA/right-censored，不补零。
- proof 失败：run 隔离，修复后独立重跑 proof。
- 训练 diverged：保留记录，按预注册排除规则处理。
- 服务器长时间无空闲：队列等待，不停止其他项目。

## 6. 每日交付物

每天结束前生成：

1. `progress.json`：已完成、运行中、等待、失败 job 数；
2. `ledger_slice.jsonl`：当天新完成 run；
3. `proof_status.json`：proof 接受/拒绝；
4. `sync_manifest.json`：辅机到主机的文件与 SHA；
5. `daily_note.md`：异常、决策、是否需要 amendment。

## 7. 风险缓冲

- 其他项目占用 GPU：按 50% 可用率预留 10–21 天窗口。
- 保守 GPU-hours 680；若超过 720 或 21 天仍未完成 S1–S4，优先保证核心 C1–C4 与确认子集，外部/机制子集顺延并记录原因。
- 若主结果触发停止/转向规则，立即停止后续子集，不浪费算力追求“正结果”。
