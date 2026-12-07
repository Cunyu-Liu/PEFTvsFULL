# 预注册协议：RNA-LM 资源感知适配与模型替代前沿

> Preregistration ID：`RNA-LM-RESOURCE-SUBSTITUTION-20261207`  
> 版本：v1.0，**已冻结**  
> 冻结时间：2026-12-07T15:43:26+08:00（Asia/Shanghai）  
> 机器可读版本：`preregistration_20261207.json`  
> 状态：正式实验前协议；任何变更必须写入 dated amendment，不得静默修改。

## 1. 目标与假设

目标：在 RNA-LM 中确定**较大的 PEFT 模型何时能以更少标签或更低实测成本替代较小的 Full-FT 模型**，并验证任务条件化决策规则能否跨模型家族泛化。

- **H1**：较大 PEFT 可在部分 RNA 任务中以更少标签达到较小 Full-FT 的参考性能，且在至少两个模型家族中复现。
- **H2**：替代边界由规模差、策略/rank、tuned LR、任务信号、split 与资源预算共同决定。
- **H3**：优化可达性、低秩容量、正则化/retention 与任务信号产生可区分的机制预测。
- **H4**：预注册的资源感知决策规则能在 held-out 任务/家族上优于固定 LoRA、固定 Full 和简单规模规则。

## 2. 核心设计

### 2.1 模型阶梯

| 家族 | 小模型参考 | 中模型 | 大模型候选 |
|---|---|---|---|
| RiNALMo | micro 33.4M | mega 148M | 650M |
| RNA-Sc controlled | 30M（实际 33.2M） | 100M（实际 91.6M） | 300M（实际 302.1M） |

外部验证：RNA-FM 99.5M、ERNIE-RNA 85.7M 作为相对 RiNALMo-micro 的跨家族候选；SpliceBERT 用于剪接类补充验证。

### 2.2 任务与 split

核心任务：

- modification：m6A AUC；
- mrl：Pearson r；
- secondary-structure：pair-F1；
- crispr-off-target：PR-AUC。

每个任务使用 random 与 family 两种 split。低信号 floor 预先冻结，低于 floor 的单元只作描述。

### 2.3 标签预算与种子

- 标签预算：`n = 1000 / 2000 / 3000`。
- 主种子：17 / 29 / 43。
- 确认种子：101 / 127。
- 确认子集：modification 与 secondary-structure。

### 2.4 策略与 LR

- 主策略：Full-FT、LoRA；LoRA `rank=8, alpha=4`。
- DoRA/IA3 仅用于机制子集，不进入主比较。
- RiNALMo/RNA-FM/ERNIE-RNA 使用已归档的 validation-tuned LR，按 `model × task × split × strategy` 精确匹配。
- RNA-Sc 在主实验前用 seed 17、n=1000 做 validation-only LR 校准：
  - Full：1e-5 / 3e-5 / 1e-4；
  - LoRA：1e-4 / 3e-4 / 1e-3。
- 禁止使用 test 选 LR。

## 3. 替代定义与估计目标

### 3.1 参考性能

- C1/C2/C5/C6：使用归档 tuned 表中较小 Full-FT 在同 seed、同 task、同 split 的全量测试性能。
- C3/C4：新跑 RNA-Sc-30M/100M Full-FT 全量参考，覆盖 5 seeds。
- 确认种子额外跑匹配参考，禁止用候选自己的 test 结果定义 target。

### 3.2 替代事件

候选在较低 actual_n 下达到匹配 seed 的 Full-FT 参考测试指标，且绝对差不超过 **0.02**。

- 主要估计目标：`actual_n_ratio = candidate_actual_n / reference_full_data_actual_n`。
- 次要估计目标：GPU-hours、峰值显存、checkpoint 体积、推理延迟。
- n=3000 仍未达标：right-censored，不 impute 0 或无穷。
- CI 覆盖 0 不等于等价；等价主张必须使用 TOST，margin=0.02。

## 4. 六组主要比较

| ID | 候选 | 参考 | 层级 |
|---|---|---|---|
| C1 | RiNALMo-650M LoRA | RiNALMo-mega Full | core |
| C2 | RiNALMo-mega LoRA | RiNALMo-micro Full | core |
| C3 | RNA-Sc-300M LoRA | RNA-Sc-100M Full | core |
| C4 | RNA-Sc-100M LoRA | RNA-Sc-30M Full | core |
| C5 | RNA-FM LoRA | RiNALMo-micro Full | external |
| C6 | ERNIE-RNA LoRA | RiNALMo-micro Full | external |

## 5. 统计计划

- 以 paired seed 为基本单位。
- 主摘要：main seeds 的 `actual_n_ratio` 中位数与 paired-seed bootstrap 95% CI。
- Bootstrap：20,000 次，seed=20261207。
- 多重比较：对 4 core comparisons × 4 tasks × 2 splits = 32 个主单元使用 Holm 校正。
- 敏感性分析：reached-only、right-censored survival、排除低信号、受控计时子集。
- 不把 shared-GPU wall time 当受控算力证据。

## 6. 实验阶段与预算

| 阶段 | 内容 | 预计 jobs |
|---|---|---:|
| S0 | RNA-Sc LR 校准 | 120 |
| S1 | C1–C4 核心标签曲线 | 288 |
| S2 | RNA-Sc 全量参考 | 80 |
| S3 | 两额外种子确认子集 | 128 |
| S4 | C5–C6 外部验证 | 72 |
| S5 | 同尺度 Full/LoRA 机制子集 | 96 |
| S6 | 受控计时子集 | 24 |
| **合计** |  | **808** |

预算：

- 320–720 GPU-hours；
- 双机预计 10–21 天；
- checkpoint 400–900 GB，存辅机根盘；
- 主机只存 canonical、proof、图件和入选 checkpoint。

## 7. 成功标准

### 比较级

至少两个 task-split 单元满足：

- `median actual_n_ratio <= 0.80`；
- 3 个主种子中至少 2 个在 n=2000 前达到参考。

### 项目级

- 至少两个 core comparisons 达到比较级标准，且每个家族至少一个；
- 至少一个 external comparison 方向一致；
- H2：至少一个任务在两家族中均复现 scale×strategy 交互；
- H3：至少一个机制签名在 out-of-sample 中优于 task-only 基线；
- H4：held-out near-best rate 比最佳简单基线高至少 10 个百分点，且 budget violation 不增加。

## 8. 停止与转向

- 对称 tuned LR 后替代消失：停止策略替代主线，转向优化感知资源适配。
- 仅单家族成立：降级为 preliminary case study。
- 仅标签节省、实测算力不节省：删除算力替代主张并重新评估创新性。
- 决策规则不胜过简单基线：删除通用决策规则主张。
- 机制不可区分：只报告边界，不写因果机制。

## 9. 执行与复现

- 辅机 `:29874`：训练、LR 搜索、checkpoint、机制探针。
- 主机 `:29375`：canonical 同步、独立 proof、最终分析。
- 每 300 秒检查一次显存门控，不抢占其他项目。
- 每格保存 `result + ledger + proof + config + log`。
- canonical 文件逐次 rsync 回主机并生成 SHA-256 manifest。
- 公开 release 前必须完成 BEACON 逐任务数据和未明确权重条款的审计。

## 10. 冻结声明

本协议于 2026-12-07 15:43:26 冻结。后续任何模型、任务、split、种子、LR、估计目标、成功标准或排除规则的变更，必须新增 amendment 文件，说明日期、原因和影响，不得覆盖本文件。
