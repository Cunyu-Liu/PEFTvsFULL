# 资产与许可证审计（2026-12-07）

> 目的：在正式训练前区分“可训练”“可内部使用”“可再分发”，避免把代码许可证误套到模型权重或上游数据。  
> 性质：研究合规记录，不构成法律意见。  
> 机器可读表：`license_audit_20261207.csv`。

## 1. 本地可复用资产

| 资产 | 本地位置 | 规模 | 状态 |
|---|---|---:|---|
| E1 closure | `最终投稿交付_20261124/e1_closure_20261128` | 32 files / 2.70 MB | 426 results + 426 proofs；canonical 分析可用 |
| EFG deep analysis | `最终投稿交付_20261124/analysis_deep_20261129` | 124 files / 5.00 MB | E/F/G 闭合、G attribution、seed sensitivity |
| Remote checkpoint archive | `最终投稿交付_20261124/remote_checkpoint_archive` | 467 files / 8.015 GB | 历史 checkpoint slim/manifest |
| EFG checkpoint archive | `最终投稿交付_20261124/remote_checkpoint_archive_efg_20261130` | 443 files / 4.197 GB | EFG checkpoint slim/manifest |
| Data audit tables | `最终投稿交付_20261124/data` | 14 files / 0.84 MB | E1/F/G ledger、LR selection、cost/performance |
| Assets | `最终投稿交付_20261124/assets` | 71 files / 13.04 MB | 图件与 meta |
| Scripts | `最终投稿交付_20261124/scripts` | 29 files / 0.44 MB | 既有分析与 proof 脚本 |

关键 canonical 文件均存在：

- `e1_closure_20261128/trio/verification.json`
- `e1_closure_20261128/canonical_e1/analysis_summary.json`
- `analysis_deep_20261129/efg_closure_summary.json`
- `analysis_deep_20261129/g_attribution/g_attribution_summary.json`
- `EFG_final_verification_20261207.json`

## 2. 已确认可用的核心资产

### 2.1 RiNALMo

- 代码：Apache-2.0。
- 权重：Zenodo record 15043668 明确为 CC BY 4.0。
- 可用尺度：micro 33M、mega 150M、giga 650M。
- 条件：引用 Penić et al. 与 Zenodo DOI；标注修改。
- 结论：**主实验可用；再分发需署名。**

### 2.2 RNA-FM

- 代码：MIT，LICENSE 文件已直接核验。
- 权重：仓库提供官方下载链接，但未单独核验 checkpoint 许可证。
- 结论：**主训练条件可用；正式再分发前需确认权重条款。**

### 2.3 SpliceBERT

- 代码：BSD-3-Clause。
- 权重与分析数据：Zenodo 7995778；记录页许可证尚未直接核验。
- 结论：**外部验证可用；再分发前需确认 Zenodo 条款。**

### 2.4 BEACON/RNABenchmark

- 代码：Apache-2.0，LICENSE 文件已直接核验。
- 数据：13 类任务来自多个上游来源；代码许可证不自动覆盖数据。
- HF community mirror 的许可证未核验，不作为 canonical 依据。
- 结论：**主实验条件可用；禁止在逐任务上游审计完成前批量再分发。**

### 2.5 RNAGym

- HF 数据页明确为 CC BY 4.0。
- 结论：**外部 held-out 验证可用；再分发需署名。**

### 2.6 ERNIE-RNA

- 官方代码：MIT。
- 官方 checkpoint：未单独核验权重许可证。
- `multimolecule/ernierna` 端口显示 AGPL-3.0。
- 结论：**优先使用官方 MIT 仓库；避免在主流程混用 AGPL 端口，除非接受其义务。**

## 2.7 四个核心 BEACON 任务的上游许可证

| 任务 | 上游来源 | 代码许可 | BEACON 数据卡 | 内部训练 | 公开再分发 |
|---|---|---|---|---|---|
| secondary-structure | bpRNA-1m | 官方仓库无明确 LICENSE | `other` | 条件可用 | 未清障 |
| modification | MultiRM | MIT | `other` | 条件可用 | 需核上游数据条款 |
| mrl | Optimus 5-Prime / GSE114002 | GPL-3.0 | `other` | 条件可用 | 未清障 |
| crispr-off-target | DeepCRISPR | Apache-2.0 | `other` | 署名可用 | 需核 ENCODE 等上游条款 |

机器可读表：`core_dataset_license_audit_20261207.csv`。

## 3. 训练与再分发决策

| 用途 | 决策 |
|---|---|
| 学术主实验训练 | RiNALMo、RNA-FM、SpliceBERT、BEACON、RNAGym、ERNIE-RNA 可在署名和来源记录条件下使用 |
| 内部结果分享 | 可用；保留来源、split、checkpoint 与修改记录 |
| 公开代码 | 可用；保留所有第三方许可证和 NOTICE |
| 公开模型权重 | RiNALMo 可署名再分发；RNA-FM/SpliceBERT/ERNIE-RNA 需先确认权重条款 |
| 公开数据集 | RNAGym 可署名再分发；BEACON 需逐任务审计，未完成前不批量发布 |
| 商业用途 | 本课题不预设商业用途；若改变用途需重新审计 |

## 4. 阻塞项与处理

1. **BEACON 逐任务数据许可证**：尚未全部确认。处理：先用于内部学术实验；发布前逐任务记录上游 DOI/许可。
2. **RNA-FM/SpliceBERT/ERNIE-RNA 权重条款**：代码许可证已确认，权重条款未全部确认。处理：优先官方来源；发布前补查 Zenodo/Drive/模型卡。
3. **社区 HF 端口**：不作为 canonical 来源，除非官方不可用且许可证已核验。
4. **内部 E1/F/G 衍生数据**：用户可控，但上游数据义务仍保留；不得宣称拥有上游数据版权。

## 5. 结论

**主实验可以进入受控训练阶段，但公开再分发尚未完全清障。** 预注册与排期可以继续；任何 release/package 动作必须在 BEACON 逐任务审计和权重条款确认后执行。
