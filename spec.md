# RNA-LM 资源感知适配与模型替代前沿：项目规格说明书（SPEC）

> 版本：v0.3（2026-12-07）  
> 性质：文献审计后已冻结预注册协议的条件性 GO 方案。  
> 立项依据：`RNA_LM_微调策略评测` 的 E1/F/G 闭合资产，以及 2026-12-07 的公开文献、代码、数据、双机与许可证审计。  
> 核心产物：`literature/search_log_20261207.md`、`literature/evidence_matrix_20261207.csv`、`four_questions_20261207.md`、`preregistration_20261207.json`、`execution_schedule_20261207.md`。

## 1. 一句话科学问题

在给定性能目标、标签预算和算力预算下，**较大的 PEFT 模型什么时候可以替代较小的 Full-FT 模型**，这种替代边界如何随模型规模、适配策略、学习率、任务、split 与资源约束变化？

本课题研究 **substitution frontier（替代前沿）**，不是另一个 PEFT 排行榜，也不是“LoRA 是否普遍更好”。

## 2. 文献审计后的定位

### 2.1 已被占用的创新空间

以下方向已相当拥挤，不能作为独立论文的主创新点：

- “PEFT 比 Full-FT 更省参数/显存”；
- “LoRA 通常能接近 Full-FT”；
- 通用跨模型规模的 PEFT 效率比较；
- PEFT 配置搜索与 Pareto 前沿；
- 单纯估计 label efficiency；
- 把参数稀疏直接当作计算高效；
- 用单一谱分析或遗忘实验解释 LoRA 与 Full-FT 的差异。

最高威胁近邻：

| 工作 | 已完成什么 | 对本课题的约束 |
|---|---|---|
| Genome Biology 2026, Borzoi PEFT | 生物序列模型上 LoRA/Locon/IA3/Houlsby vs Full，性能+显存+runtime | 不能再以“生物序列 PEFT 资源效率”为泛泛创新 |
| Post-Training Science for SFT, 2026 | Qwen/Llama 多家族、多尺度、LoRA/Full、LR/batch/rank/alpha sweep | 通用因子设计空间被大幅压缩 |
| Efficiency at Scale, 2024 | 临床 NLP 跨尺度 PEFT vs Full 的效率—性能 | 跨规模比较本身不新 |
| AutoPEFT, 2023/2024 | 多目标 PEFT 配置搜索与 Pareto 前沿 | 配置决策/Pareto 框架本身不新 |
| LoRA Is Slower Than You Think, 2025 | LoRA 不总更快，硬件/kernel/schedule 重要 | 必须实测 compute-to-target |
| Full Fine-Tuning is not the Problem, 2026 | Adam 失败可造成 apparent PEFT 优势 | 必须控制 optimizer/LR |
| Efficiently Estimating Data Efficiency, 2025 | 30 任务的 label-to-target 预测 | 标签效率估计本身不新 |
| LoRA vs Full: An Illusion of Equivalence, 2024 | 谱结构、intruder dimensions、遗忘机制不同 | 不能把 near-match 写成等价 |

### 2.2 仍可能独立的组合

已检索材料尚未直接完成以下组合：

1. **RNA-LM 专用**，而非通用 LLM、蛋白或 DNA 调控模型；
2. **至少两个模型家族、三个尺度**；
3. **Full/PEFT × 对称 tuned LR** 的干净因子设计；
4. 同时报告 **actual_n、GPU-hours、峰值显存、checkpoint、推理延迟**；
5. 用 **right-censoring + near-match/TOST** 定义替代，而不是只画 crossing；
6. 在 **leave-one-task-out、leave-one-family-out、外部 RNA 任务** 上验证决策规则；
7. 用优化动力学、表示漂移、retention、低秩秩谱区分替代/不替代机制。

因此，本课题的独立切口冻结为：

> **多家族 RNA-LM 在协议对称、标签与算力联合约束下的模型—策略替代前沿，以及可跨任务/家族验证的资源适配决策规则。**

## 3. 四个可检验问题与当前判断

### Q1. 替代是否存在且可复现？

**当前判断：可能存在，但尚未建立一般结论。**

- E1：426 results + 426 proofs；71 targets，67 reached、4 right-censored；96 crossings；crossing label-ratio 中位数 0.833。
- F：198 closed cells；tuned reference 下 47 real crossings，中位数 0.9107，53.19% 的 ratio < 1；fixed-reference 76.1% 的 label saving 降至 53.19%。
- 竞争性解释：LR/optimizer、early stopping、任务信号、split 泄漏、右删失和数据顺序。
- 可检验预测：对称 tuned LR 后替代率下降；high-signal/family-split 更可复现；第二家族方向一致但数值不同；compute-to-target 会消除一部分 label-saving 替代。

### Q2. 替代边界由什么决定？

**当前判断：由规模差、策略/rank、LR、任务信号、split、标签与算力预算共同决定。**

- G：11 task-splits × 36 cells，交互呈任务条件化；3 seeds 仅作描述性不确定性。
- 通用近邻表明 LR、batch、rank、optimizer、kernel 和 schedule 都会移动边界。
- 可检验预测：控制 LR 后仍有任务条件化 scale×strategy 交互；rank 与 frontier 呈非单调；label 与 compute 前沿不重合；family split 更保守。

### Q3. 为什么发生或不发生替代？

**当前判断：必须区分优化可达性、表达容量、正则化/retention、预训练知识调用和任务信号阈值。**

- 近邻工作已分别支持 intruder dimensions、over-amplified directions、rank-dependent acquisition-retention、optimizer failure 和 PEFT 表达上限。
- 可检验预测：优化主导时 Full-FT 改 optimizer/预算后追上；容量主导时增 rank 缩小差距；retention 主导时 PEFT 的预训练分布恢复更好；low-signal task 的 crossing 高度 seed-sensitive。
- 禁止把描述性交互直接写成因果机制。

### Q4. 决策规则能否泛化？

**当前判断：有方法贡献潜力，但尚未证明。**

- 必须与固定 LoRA、固定 Full、最大模型 PEFT、最小模型 Full、随机/经验规则比较。
- 必须通过 leave-one-task-out、leave-one-family-out 和外部 RNAGym/第二家族任务。
- 可检验预测：规则在低标签/低算力预算区收益最大；宽松预算下与简单基线差异缩小；random split 有效而 family split 失效则说明利用泄漏。

## 4. 候选实验设计

### 4.1 模型阶梯

候选方案，执行前需通过显存/吞吐 preflight：

- **Family A：RiNALMo**：micro 35M、mega 150M、giga 650M；官方代码、权重与微调脚本公开。
- **Family B：RNA-FM / mRNA-FM / ERNIE-RNA**：RNA-FM 99M、mRNA-FM 239M，ERNIE-RNA 具体尺度与显存需核验；至少形成三个可比尺度。
- **外部任务模型**：SpliceBERT 用于剪接类 held-out 验证。

若 Family B 无法形成三个尺度，不得用同一 checkpoint 的不同序列长度冒充模型尺度；应改用另一真正尺度阶梯或缩小 Q2 主张。

### 4.2 任务与 split

从 BEACON/RNABenchmark 选择 6–8 类任务，覆盖：

- 结构预测：secondary structure、contact/distance map；
- 序列功能：modification、MRL、degradation；
- 剪接：SpliceAI；
- 分类：noncoding RNA family；
- CRISPR off-target / SSI 作为补充。

每个任务同时保留 random 与 family split；预先定义 high-signal/low-signal 分层。RNAGym 作为外部 held-out 任务来源。

### 4.3 策略与调参

- 主策略：Full-FT、LoRA。
- 次策略：DoRA 或 IA3，仅在主网格完成后用于机制/稳健性验证。
- LoRA rank：8/16/32；alpha 与 target modules 预先声明。
- LR：每个 model×strategy 使用同一 validation-only 搜索空间与预算，禁止 test 调参。
- optimizer、batch、early stopping、checkpoint selection、数据顺序与 token/step 记录统一。
- 至少 5 seeds；E1/F/G 的 3 seeds 只作历史资产，不冒充新主实验。

### 4.4 资源轴

每格必须记录：

- actual_n 与 requested_n；
- GPU-hours（受控计时）；
- 峰值显存与显存—时间曲线；
- 可训练参数、checkpoint 体积；
- 推理延迟与吞吐；
- 训练 steps、tokens、batch 与 early-stopping epoch。

共享 GPU 的 wall-time 只作探索性描述，除非有受控计时。

### 4.5 估计目标与统计

- **主要估计目标**：达到参考性能所需的 actual_n 与 GPU-hours。
- **替代事件**：候选在预设预算内达到参考性能，并满足 near-match margin。
- **右删失**：未达标格进入 survival / competing-risk 分析，不删除、不 impute。
- **等价**：若使用“equivalent”，必须预设 TOST 或等价检验；CI 覆盖 0 不是等价。
- **不确定性**：paired-seed bootstrap；5 seeds 后再评估是否需要层级模型。
- **多重比较**：预先声明主要任务/对比与 FDR 或 Holm 规则。
- **低信号**：预先定义 floor 与排除规则，不能事后挑选。

### 4.6 机制诊断

- LR 响应面与训练动力学；
- validation gap、梯度范数、update energy；
- 表示漂移与预训练分布恢复；
- retention probes；
- LoRA 更新秩谱与 Full-FT 更新谱；
- 预训练暴露度/家族泄漏分解。

机制探针必须产生相互竞争的预测，不能只做事后相关。

### 4.7 决策规则

输入特征限于训练前可获得的信息：task/split、signal、sequence length、n、scale gap、LR sensitivity、resource budget。

验证：

- leave-one-task-out；
- leave-one-model-family-out；
- 外部 RNAGym/SpliceBERT 任务；
- 与固定 LoRA、固定 Full、最大模型 PEFT、最小模型 Full、随机/经验规则比较；
- 报告 near-best rate、regret、budget violation rate 与校准度。

## 5. E1/F/G 复用边界

| 资产 | 可复用 | 不可写成 |
|---|---|---|
| E1 426/426 + proof | preliminary label-matching case study；假设生成；pipeline 验证 | 策略因果、统计等价、一般 scale law |
| F 198 closed | 协议依赖证据；tuned-reference 边界；统计流程模板 | 跨家族通用替代率 |
| G 11×36 | 任务条件化交互假设；seed 敏感性流程 | 总体显著性、单一机制 |
| E 180 closed | 标签曲线饱和/右删失处理经验 | 独立替代前沿结论 |

## 6. 创新性风险与转向规则

### 6.1 创新性杀手

- 若只重复通用跨尺度 PEFT 效率比较；
- 若只展示 E1 式标签交换图；
- 若替代优势在对称 LR/optimizer 后消失；
- 若 compute-to-target 无优势；
- 若只有一个 RNA 家族成立；
- 若决策规则不能超过简单基线；
- 若机制无法与优化、数据顺序和任务信号区分。

### 6.2 转向规则

- **替代消失**：转向优化感知的资源适配，不宣称策略替代。
- **单家族成立**：降级为 preliminary case study，不作为独立论文主线。
- **仅标签有效**：放弃算力替代主张，重新评估剩余创新性。
- **规则无效**：放弃通用 routing/decision 主张。
- **机制不可区分**：只报告边界，不写因果机制。
- **任何主结果不支持正向替代**：停止该主线，不包装成负结果。

## 7. 数据、代码与许可证

已确认公开：

- RiNALMo：Apache-2.0，35M/150M/650M 权重与微调脚本。
- RNA-FM：MIT，RNA-FM/mRNA-FM 与教程。
- SpliceBERT：BSD-3-Clause，Zenodo 权重/数据。
- BEACON/RNABenchmark：Apache-2.0，13 类任务与多模型 checkpoint。
- RNAGym：公开 HF 数据仓库，完整许可证审计待做。
- Borzoi/Baskerville：Apache-2.0，最近邻方法与代码。
- 蛋白 PEFT：MIT，pre-release。
- Clinical efficiency：MIT，但 MIMIC-III/i2b2 需数据协议。
- AutoPEFT：Apache-2.0。

四个核心 BEACON 任务的上游审计已完成：

| 任务 | 上游来源 | 代码许可 | BEACON 数据卡 | 内部训练 | 公开再分发 |
|---|---|---|---|---|---|
| secondary-structure | bpRNA-1m | 无明确 LICENSE | `other` | 条件可用 | 未清障 |
| modification | MultiRM | MIT | `other` | 条件可用 | 需核上游数据条款 |
| mrl | Optimus 5-Prime / GSE114002 | GPL-3.0 | `other` | 条件可用 | 未清障 |
| crispr-off-target | DeepCRISPR | Apache-2.0 | `other` | 署名可用 | 需核 ENCODE 等上游条款 |

执行前审计已完成，但公开 release 仍受 bpRNA、Optimus/GEO、MultiRM 上游数据及 RNA-FM/SpliceBERT/ERNIE-RNA 权重条款阻塞。证据：`asset_license_audit_20261207.md`、`core_dataset_license_audit_20261207.csv`。

## 8. 验收标准

1. 文献覆盖与限制记录完整，不把未检索到写成不存在。
2. 证据矩阵覆盖 question/data/mechanism/task/evaluation/evidence 六维。
3. 四问均有依据、缺口、竞争性解释和可检验预测。
4. 预注册在实验前冻结：模型、任务、split、seeds、LR、估计目标、右删失、near-match/TOST、排除规则。
5. 每格 result+ledger+独立 proof 三重对账。
6. 所有图、表、正文数字绑定 canonical source 与 SHA。
7. 强断言仅在跨任务、跨家族与 held-out 验证后写入。
8. 未完成项不得写成结论；竞争性解释与转向条件必须保留。

## 9. 当前状态

- [x] 新课题目录与四问框架建立（2026-12-07）。
- [x] 系统文献、代码与数据检索；日志与限制已记录。
- [x] 最接近工作证据矩阵与否定性创新性审计完成。
- [x] 四问逐条回答与可检验预测完成。
- [x] 预注册 v1.0 冻结：`preregistration_20261207.json` / `.md`；808 jobs，320–720 GPU-hours。
- [x] 复用资产、核心数据集/模型许可证审计与双机排期完成；公开 release blocker 已记录。
- [x] D0 基础设施部署：808 格队列、独立显存门控 scheduler、双机小文件同步 watcher、独立 test-only proof；静态/合成自检通过并建立 Git 基线。
- [x] 真实 GPU micro dry-run 闭环：两任务收敛、proof PASS、主机非正式导入、重复提交 exit 75。
- [ ] S0 120 格 RNA-Sc LR 校准（已启动，首格准入）。
- [ ] 新实验训练、独立 proof、机制诊断与外部验证。
