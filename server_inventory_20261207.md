# 双机资产与运行环境清单（2026-12-07）

> 盘点时间：2026-12-07 15:30–15:40（Asia/Shanghai）  
> 原则：不抢占其他项目；新任务使用显存门控队列；共享 `/teams` 接近写满，新 checkpoint 放辅机根盘。

## 1. 主服务器：canonical、proof 与最终同步

| 项目 | 状态 |
|---|---|
| SSH | `root@px2-jcy.matpool.com:29375` |
| Hostname | `ZDLg6Y` |
| GPU | 1 × RTX 5090，32,607 MiB |
| 初始占用 | 26,044 MiB，100% 利用率 |
| 根盘余量 | 24 GB |
| `/teams` 余量 | 144 GB（99% 已用） |
| 代码 | `/home/cunyuliu/rna-ft-eval` |
| Python | `/home/cunyuliu/llr_env/bin/python` |
| Torch | `2.11.0+cu128` |
| PEFT | `0.13.2`，经 `/root/rna-ft-eval/pypath` 注入 |
| BEACON 数据 | `/root/rna-ft-eval/data/beacon_raw`，约 3.5 GB |
| HF cache | `/root/hf_home`，约 24 GB |
| 既有 artifact | `/root/rnaft` 约 55 GB；共享 artifact 路径已满 |

当前有 EFG scheduler/watcher、RNA-Sc、CodonFlow、RARESeq 等任务。**不停止、不抢占。**

## 2. 辅服务器：训练与 checkpoint 主存储

| 项目 | 状态 |
|---|---|
| SSH | `root@px2-jcy.matpool.com:29874` |
| Hostname | `PlmGGO` |
| GPU | 1 × RTX 5090，32,607 MiB |
| 初始占用 | 17,511 MiB，100% 利用率 |
| 根盘余量 | 2.2 TB |
| `/teams` 余量 | 144 GB（99% 已用） |
| 代码 | `/home/cunyuliu/rna-ft-eval` |
| Python | `/home/cunyuliu/llr_env/bin/python` |
| Torch | `2.11.0+cu128` |
| PEFT | `0.13.2`，经 vendored pypath |
| BEACON 数据 | `/root/rna-ft-eval/data` 软链到共享 runtime |
| RNA-Sc weights | `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/weights` |

已确认可读的 RNA-Sc checkpoint：

| 模型 | 实际参数量 | 文件 |
|---|---:|---|
| RNA-Sc-30M | 33.21M | `RNA-Sc-30M_s17/ckpt_nt1900121822_step202784.pt` |
| RNA-Sc-100M | 91.63M | `RNA-Sc-100M_s17/ckpt_nt1900122218_step202784.pt` |
| RNA-Sc-300M | 302.11M | `RNA-Sc-300M_s17/ckpt_nt1900122218_step202784.pt` |

当前有 EFG scheduler、RARESeq、RNA-Sc post-training 等任务。**不停止、不抢占。**

## 3. 可复用代码与数据

- `rnafteval` 已支持 RiNALMo micro/mega/650M、RNA-FM、ERNIE-RNA、SpliceBERT、RNA-Sc 受控家族等 loader。
- 已支持 Full、LoRA、DoRA、IA3、prefix、frozen、head-only。
- 已有 BEACON 13 类任务数据；本课题优先使用 secondary-structure、modification、mrl、degradation、spliceai、noncoding-rna-family、crispr-off-target、ssi。
- 既有 E1 queue 的显存门控范围为 4,000–23,000 MiB；新队列按模型/策略/序列长度重新标定，不直接照搬。
- 既有 runner 采用 `bestval`、resume、ledger 和 no-preempt 模式，可复用。

## 4. 存储与同步策略

- 辅机新 checkpoint 根目录：`/root/rna_resource_adaptation`。
- 主机 canonical 根目录：`/home/cunyuliu/rna-resource-adaptation`。
- 辅机保存完整训练 checkpoint、日志、机制探针与临时结果。
- 主机只接收 canonical JSON/CSV、proof、图件和入选 checkpoint，控制磁盘占用。
- 同步使用 `rsync`，每次记录文件清单与 SHA-256。
- 不向 `/teams` 写新的大批量 artifact。

## 5. 排期原则

1. 每个服务器单 GPU，同一时刻只跑一个重型任务。
2. 新队列每 300 秒检查一次空闲显存，达到门限才启动。
3. Full-FT 与大模型 LoRA 分队列；小模型任务可在显存确实富余时并行。
4. 辅机优先跑新实验；主机保留 proof、分析和最终同步容量。
5. 不频繁人工监控 GPU；由 scheduler 记录状态，出现连续失败再介入。

## 6. 结论

双机可以支撑本课题的受控实验，但必须采用**辅机训练、主机 canonical/proof、显存门控、根盘存储、结果回传**的模式。当前不需要新增机器，也不需要停止其他项目。
