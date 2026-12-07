# 文献、代码与数据检索日志（2026-12-07）

> 课题：RNA-LM 资源感知适配与模型替代前沿  
> 检索日期：2026-12-07（Asia/Shanghai）  
> 目的：判断“较大 PEFT 模型何时替代较小 Full-FT 模型”的独立研究空间，优先寻找可能否定创新性的近邻工作。  
> 结论边界：本日志记录的是**已覆盖来源与已核验证据**，不是“全球穷尽检索”；未命中不等于不存在。

## 1. 检索范围与纳入标准

### 1.1 核心问题

1. 替代是否存在且可复现？
2. 替代边界由规模、策略、LR、任务、split、标签/算力预算中的哪些因素决定？
3. 替代/不替代的机制是什么？
4. 决策规则能否在未见模型家族和任务上泛化？

### 1.2 纳入标准

- 直接比较 PEFT/LoRA 与 Full-FT 的性能、参数、显存、运行时间、数据效率或泛化。
- 研究模型规模、策略、学习率、任务或数据预算的交互。
- 提出 PEFT/Full-FT 的表达上限、优化动力学、遗忘/retention 或替代边界理论。
- RNA/蛋白/调控序列基础模型的微调、PEFT、benchmark、代码、权重或数据。
- 资源约束下的适配、配置搜索、Pareto 前沿或策略选择。

### 1.3 优先排除与降权

- 只报告可训练参数减少、没有性能或时间对照的教程/博客。
- 与适应策略无关的通用模型缩放。
- 仅在单一任务上报告 LoRA 略好/略差、没有机制或资源轴的工作。
- 无法核验一手来源的 AI 搜索摘要。

## 2. 广域 API 检索

执行脚本：`scripts/search_literature_20261207.py`  
原始日志：`literature/search_log_20261207.json`  
原始结果：`literature/search_results_20261207.json`

| 来源 | 查询组 | 结果数 |
|---|---|---:|
| arXiv | PEFT vs Full | 50 |
| arXiv | model substitution | 7 |
| arXiv | compute-optimal fine-tuning | 50 |
| arXiv | label efficiency | 50 |
| arXiv | RNA language model + fine-tuning/adapter/PEFT | 0 |
| arXiv | protein language model + fine-tuning/adapter/PEFT | 50 |
| Crossref | PEFT vs Full comparative study | 50 |
| Crossref | compute-efficient fine-tuning | 50 |
| Crossref | RNA language model fine-tuning | 50 |
| GitHub | PEFT vs Full | 50 |
| GitHub | RNA language model fine-tuning | 5 |
| GitHub | RiNALMo | 11 |
| GitHub | BEACON RNA benchmark | 1 |
| GitHub | model substitution fine-tuning | 7 |
| Hugging Face models | RiNALMo / RNA-FM / ERNIE-RNA / SpliceBERT | 13 / 10 / 5 / 9 |
| Hugging Face datasets | BEACON RNA / RNAGym / noncoding RNA family | 2 / 2 / 1 |

合计：**473 条原始记录，460 条去重记录**。

### 2.1 检索词示例

- `all:"parameter-efficient fine-tuning" AND all:"full fine-tuning"`
- `all:"model substitution" AND (all:"fine-tuning" OR all:"adaptation")`
- `all:"compute" AND all:"fine-tuning" AND (all:"large language model" OR all:"protein" OR all:"RNA")`
- `all:"label efficiency" AND (all:"fine-tuning" OR all:"adaptation")`
- `(TITLE_ABS:"RNA language model" OR TITLE_ABS:"RNA-LM") AND (TITLE_ABS:"fine-tuning" OR TITLE_ABS:"adapter" OR TITLE_ABS:"parameter-efficient")`

完整查询词见 `search_log_20261207.json`。

### 2.2 失败与限制

- Semantic Scholar：4 次 HTTP 429，未获得结果。
- Europe PMC：3 次 HTTP 503，未获得结果。
- arXiv 的 RNA 精确查询返回 0 条，只说明该布尔查询过窄；后续用精确题名和 Google 补查到 RNA-FM、SpliceBERT、BEACON 等一手来源。
- AutoGLM deepresearch 的本地 token 服务 `127.0.0.1:53699` 未启动；AMiner Token 未配置。因此未把这两类来源算入覆盖。
- 未覆盖：部分付费墙全文、未公开代码、未公开数据、非英语期刊、会议 workshop 的全部记录。

## 3. 定向补查

定向结果文件：

- `literature/targeted_arxiv_20261207.json`
- `literature/targeted_efficiency_arxiv_20261207.json`
- `literature/targeted_crossref_20261207.json`
- `literature/targeted_github_20261207.json`
- `literature/search_log_supplementary_20261207.json`

### 3.1 精确题名与 DOI 核验

| 工作 | 核验结果 |
|---|---|
| RiNALMo | Nature Communications 2025，DOI `10.1038/s41467-025-60872-5` |
| BEACON | bioRxiv 2024 / NeurIPS 2024，DOI `10.1101/2024.06.22.600190` |
| RNA-FM | arXiv `2204.00300`；Nature Methods 关联 DOI `10.1038/s41592-024-02487-0` |
| ERNIE-RNA | Nature Communications 2025，DOI `10.1038/s41467-025-64972-0` |
| SpliceBERT | Briefings in Bioinformatics 2024，DOI `10.1093/bib/bbae163`；预印本 DOI `10.1101/2023.01.31.526427` |
| Borzoi PEFT | Genome Biology 2026，DOI `10.1186/s13059-026-03935-0` |
| 蛋白 PEFT | PNAS 2024，DOI `10.1073/pnas.2405840121` |
| Clinical efficiency | Artificial Intelligence in Medicine 2024，DOI `10.1016/j.artmed.2024.103002` |

### 3.2 一手代码/数据核验

| 资产 | 核验状态 | 许可证/可用性 |
|---|---|---|
| RiNALMo | 官方仓库与 README 已读 | Apache-2.0；35M/150M/650M 权重；微调脚本 |
| RNA-FM | 官方仓库与 README 已读 | MIT；RNA-FM/mRNA-FM；教程与权重链接 |
| SpliceBERT | 官方仓库与 README 已读 | BSD-3-Clause；Zenodo 权重与分析数据 |
| BEACON/RNABenchmark | 官方仓库与 README 已读 | Apache-2.0；13 类任务；多模型 checkpoint；数据经 Google Drive/HF 镜像 |
| RNAGym | HF 数据卡元数据已核 | 公开 fitness/structure 数据；完整许可证审计待做 |
| 蛋白 PEFT | 官方仓库已读 | MIT；pre-release；PPI/symmetry 配置 |
| Clinical efficiency | 官方仓库已读 | MIT；MIMIC-III/i2b2 需数据协议 |
| Borzoi PEFT | 论文全文与 Baskerville 仓库已读 | Apache-2.0；转移学习代码集成 |
| AutoPEFT | 官方仓库已读 | Apache-2.0；GLUE/SuperGLUE 搜索代码 |

## 4. 最可能否定创新性的工作

按威胁程度排序：

1. **Genome Biology 2026, Borzoi PEFT**：已在生物序列模型上比较 LoRA/Locon/IA3/Houlsby 与 Full-FT，并实测参数、显存和运行时间。它否定了“生物序列 PEFT 资源效率”作为泛泛创新点。
2. **Post-Training Science for SFT（2026）**：已在 Qwen/Llama 两家族、多尺度、LoRA/Full、LR/batch/rank/alpha 上做系统 sweep，直接压缩通用因子设计创新空间。
3. **Efficiency at Scale（2024）**：已在临床 NLP 跨模型尺度比较 PEFT 与 Full-FT 的效率—性能。
4. **AutoPEFT（2023/2024）**：已做 PEFT 配置的多目标搜索与 Pareto 前沿。
5. **LoRA Is Slower Than You Think（2025）** 与 **Adaptation Circuits（2026）**：直接说明参数稀疏不等于计算高效。
6. **Efficiently Estimating Data Efficiency（2025）**：已在 30 个任务上做 label-to-target 预测，压缩“标签预算估计”本身的创新空间。
7. **Full Fine-Tuning is not the Problem（2026）**：证明 apparent PEFT 优势可能来自 Adam 失败而非参数化，构成关键竞争性解释。
8. **LoRA vs Full: An Illusion of Equivalence（2024）**、**Look Within or Look Beyond?（2025）**、**QLoRA Acquisition-Retention Frontier（2026）**、**Not Intruders, but Over-Amplified Directions（2026）**：共同表明等价、表达上限、rank 与遗忘机制已被深入研究。

## 5. 初步创新性判断

**仍有独立空间，但必须收窄。**

已检索材料没有直接完成以下组合：

- RNA-LM 而非通用 LLM 或 DNA 调控模型；
- 至少两个模型家族、三个尺度；
- Full/PEFT 与对称 tuned LR 的干净因子设计；
- 同时报告 actual_n、GPU 时、峰值显存、checkpoint 与推理成本；
- 以 label/compute-to-target、right-censoring 和 near-match/TOST 定义替代；
- leave-one-task-out、leave-one-family-out 和外部 RNA 任务上的决策规则验证；
- 用优化动力学、表示漂移、retention 和低秩秩谱解释替代/不替代。

因此，独立切口应表述为：

> **RNA-LM 多家族、多尺度、协议对称条件下的标签—算力联合替代前沿，而非“LoRA 更省资源”或“PEFT 与 Full 等价”。**

若仅重复通用跨尺度 PEFT 效率比较，创新性不足；若仅展示 E1 式标签交换图，也只能是 preliminary case study。

## 6. 产物索引

- 广域原始结果：`literature/search_results_20261207.json`
- 广域机器日志：`literature/search_log_20261207.json`
- 定向 arXiv：`literature/targeted_arxiv_20261207.json`
- 定向效率 arXiv：`literature/targeted_efficiency_arxiv_20261207.json`
- 定向 Crossref：`literature/targeted_crossref_20261207.json`
- 定向 GitHub：`literature/targeted_github_20261207.json`
- 补充核验日志：`literature/search_log_supplementary_20261207.json`
- 证据矩阵：`literature/evidence_matrix_20261207.csv`
