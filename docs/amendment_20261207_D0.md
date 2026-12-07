# D0 队列澄清与重复执行修订记录

- 日期：2026-12-07（Asia/Shanghai）
- 预注册：`RNA-LM-RESOURCE-SUBSTITUTION-20261207` v1.0，frozen SHA-256 `6268e43f61dd36d954574b4b9d673bccd3201dadf547d4d85168fa6eeaa2ece5`
- 性质：只冻结执行歧义，不改变科学问题、估计目标、成功标准或停止规则。

## 1. S0 的 120 格定义

S0 使用以下 5 个 model×strategy 组合，每个组合覆盖 4 任务×2 split×3 LR：

- RNA-Sc-30M Full
- RNA-Sc-100M Full
- RNA-Sc-100M LoRA
- RNA-Sc-300M Full
- RNA-Sc-300M LoRA

因此 `5×4×2×3=120`。RNA-Sc-30M LoRA 不在 S0 中，因为下游预注册比较没有该组合。Full LR 网格为 `1e-5, 3e-5, 1e-4`；LoRA LR 网格为 `1e-4, 3e-4, 1e-3`。所有 S0 使用 seed 17、requested_n=1000，只允许 validation 信号选 LR。四个 runner 在 best-validation checkpoint 上额外记录 `best_val_metric`（modification=m6A AUC、mrl=Pearson r、secondary-structure=pair-F1、crispr-off-target=PR-AUC），LR 选择器优先使用该验证任务指标；validation loss 仅作收敛与后备信号，测试集不参与选择。

## 2. 808 次执行中的 88 次有意重复

808 是预注册的执行次数，不是唯一训练配置数。以下重复必须保留，因为它们分别服务确认、机制或受控计时目的：

- S3：16 个 RNA-Sc 全量参考格与 S2 同配置，使用 `_ra_s3` 后缀；
- S5：48 个 LoRA n=3000 格与 S1 同配置，使用 `_ra_s5` 后缀；
- S6：24 个受控计时格与 S1 同配置，使用 `_ra_s6` 后缀。

每个重复格在 `queue/jobs_20261207.json` 中都有 `overlap_of` 指向源格。不同后缀产生不同 run_id、artifact 目录和 ledger claim，避免被旧 run 去重。分析时不得跨后缀混用墙钟；只有 S6 的受控计时可支撑 GPU-hours-to-target 主张。

## 3. S5 与 S6 的固定坐标

- S5 两任务固定为 `modification` 与 `secondary-structure`；模型为 RiNALMo-mega/650M 与 RNA-Sc-100M/300M，Full/LoRA，random/family，seed 17/29/43，n=3000。
- S6 固定为 C1（RiNALMo-650M LoRA）与 C3（RNA-Sc-300M LoRA），`modification` 与 `secondary-structure`，random/family，seed 17/29/43，n=3000。

## 4. 隔离契约

- 所有项目 run_id 保持 runner 的 `ft_` 前缀。
- 所有项目 `out_suffix` 必须以 `_ra_` 开头；同步 watcher 同时校验前缀与后缀，拒绝其他项目。
- 独立 ledger：`/root/rna_resource_adaptation/ledger.jsonl`。
- 独立 artifact root：`/root/rna_resource_adaptation/artifacts`。
- 主机 canonical root：`/home/cunyuliu/rna-resource-adaptation`。
