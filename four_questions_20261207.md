# 四问逐条回答：依据、缺口、竞争性解释与可检验预测

> 版本：v0.2（2026-12-07）  
> 状态：文献审计后的**可检验假设稿**，不是最终实验结论。  
> 证据索引：`literature/evidence_matrix_20261207.csv`；检索限制：`literature/search_log_20261207.md`。

## 0. 共同前提与 claim boundary

本课题研究的是**替代前沿**，不是策略排行榜：

- 参考对象：较小模型的 Full-FT，在相同任务、split、标签预算和预设性能目标下。
- 候选对象：较大模型的 PEFT（优先 LoRA，可扩展 DoRA/IA3）。
- 替代事件：候选以更少 actual_n 或更低实测 GPU-hours 达到参考性能，并满足预设 near-match margin。
- 右删失：在最大标签/训练预算内未达标的格保留为 right-censored，不 impute 为 0 或无穷。
- 统计边界：CI 覆盖 0 不等于等价；若要写“等价”，必须预设 TOST 或等价检验。
- 当前 E1/F/G 只是 preliminary case study：E1 同时改变规模、策略和固定 LR；F 显示参考协议敏感；G 只有 3 seeds 且为描述性不确定性。

---

## Q1. 替代是否存在且可复现？

### 当前回答

**可能存在，但尚未建立可复现的一般结论。** 内部 E1 已提供探索性证据：在 71 个目标中，67 个 reached、4 个 right-censored，出现 96 个 crossings；crossing label-ratio 中位数为 0.833，reached-only 中位数为 0.8。F 在 tuned reference 下仍有 47 个真实 crossings，但 label saving 从 fixed-reference 的 76.1% 降到 53.19%。这说明“较大 PEFT 用更少标签替代较小 Full-FT”在某些 RNA 任务格中可能出现，但比例和 margin 强烈依赖任务与协议。

### 依据

- **INT-E1**：426 个结果与 426 个独立 proof；69 个 task/split/target 设计单位中的 71 个 target 形成可审计曲线；存在明显任务异质性与右删失。
- **INT-F**：198 个闭合细胞；tuned reference 下 53.19% 的 crossing ratio 小于 1，中位数 0.9107，接近 1，说明多数优势不大。
- **W-BORZOI**：在 DNA 调控序列模型上，LoRA 以 0.5% 可训练参数、38.6% 显存和 34.9% 运行时间接近 Full-FT，证明生物序列领域确实存在资源替代现象。
- **W-EFF-SCALE**：临床 NLP 中 LoRA 常能接近 Full-FT，但效果随任务和模型尺度变化。
- **W-SCALE-EFF**：下游微调存在显著 Pareto 低效配置，模型规模并不总能转化为性能。

### 缺口

1. E1 只有一个 RiNALMo 家族，且规模、策略、固定 LR 同时改变。
2. 没有第二个 RNA 模型家族的独立复现。
3. 没有对称 tuned LR 下的 Full/PEFT 因子网格。
4. 没有统一、受控的 GPU-hours-to-target；现有 wall-time 不能直接当成本结论。
5. 没有预先注册的 near-match margin、TOST 或多重比较规则。
6. 3 seeds 只能做描述性不确定性，不能支撑总体显著性断言。

### 竞争性解释

- **LR/优化器混杂**：Full-FT 可能使用了次优 LR 或 Adam 设置；`W-OPTIM` 已证明 apparent PEFT 优势可来自 Adam 失败。
- **early stopping 与 checkpoint 选择**：候选和参考可能在不同验证噪声下选点。
- **任务信号与类别不平衡**：低信号任务可能产生“假 crossing”。
- **数据顺序与 batch 语境**：相同 actual_n 不等于相同梯度步数或 token 数。
- **pretraining overlap**：家族 split 与 random split 的预训练泄漏程度不同。
- **右删失处理**：只分析 reached targets 会高估替代率。

### 可检验预测

- **P1.1**：在预设 high-signal 任务和 family split 中，较大 PEFT 的替代概率将高于 low-signal 任务。
- **P1.2**：对称 tuned LR 后，总体替代率将低于 fixed-LR E1 的探索性比例。
- **P1.3**：替代率在第二个 RNA 家族中方向一致，但绝对数值不同；若完全一致，反而提示协议或实现假象。
- **P1.4**：加入 GPU-hours 后，一部分“label-saving”替代会消失，因为 PEFT 可能需要更多 steps 或更慢 kernel。

### 判定与停止规则

- 若在至少两个家族、各至少两个 high-signal 任务中重复出现低于预设 margin 的 label/compute-to-target 替代，则 Q1 获得支持。
- 若所有家族/任务中候选均未接近参考，或优势在对称 LR 后完全消失，停止“替代前沿”主线，不包装成负结果。

---

## Q2. 替代边界由什么决定？

### 当前回答

**边界应由规模差、策略/rank、LR、任务信号、split、标签预算和算力预算共同决定，而不是由模型参数或策略单独决定。** G 已显示 RiNALMo 的 scale×strategy 交互具有任务条件化特征；F 显示参考调优会移动边界；通用文献则表明 LR、batch、rank、优化器和硬件都会改变 PEFT/Full 的相对效率。

### 依据

- **INT-G**：11 个 task-splits 全部完成，每格 36 个细胞；交互方向随任务/split 变化，3-seed bootstrap 仅作描述。
- **INT-F**：tuned reference 使 label saving 从 76.1% 降至 53.19%，直接证明协议依赖性。
- **W-POSTSCI**：跨 Qwen/Llama、dense/MoE、0.6B–235B 的 SFT sweep 显示最优 LR/batch 随 scale/family/data 移动。
- **W-AUTOPEFT**：PEFT 最优配置是任务相关的 Pareto 集合，不是单一静态配置。
- **W-QLORA**：rank 诱导 acquisition-retention frontier。
- **W-SLOWER / W-CIRCUITS**：参数稀疏不等于计算高效；step count、kernel 和 schedule 都会改变资源边界。
- **W-THEORY / W-SUBSET**：低秩任务偏移有利于 LoRA，而复杂任务可能触及 PEFT 表达上限。

### 缺口

1. 缺少 3+ 尺度 × Full/LoRA × 对称 tuned LR 的完全因子设计。
2. 缺少 rank/alpha 与策略的分离；否则无法区分“策略效应”和“容量效应”。
3. 缺少 batch、token/step、early stopping 和数据顺序的统一语境。
4. 缺少跨任务类型的预注册分层，例如结构预测、序列功能、修饰/表达、剪接。
5. 缺少 actual_n、GPU-hours、峰值显存、checkpoint、推理延迟的联合前沿。

### 竞争性解释

- 表面上的 scale×strategy 交互可能只是 scale×LR 交互。
- 任务异质性可能来自指标尺度和类别不平衡，而非生物学机制。
- family split 的优势可能来自泄漏差异，而非真正的泛化边界。
- PEFT 的显存优势可能在长序列 RNA 任务中被激活值主导而缩小。
- 参考性能 target 的选择会显著改变 crossing 位置。

### 可检验预测

- **P2.1**：控制 LR 后，scale×strategy 交互仍存在于至少一类 high-signal 任务，但不会跨所有任务同向。
- **P2.2**：rank 增加会先扩大可达性能边界，再因 retention/过拟合收窄；最优 rank 随任务信号和 n 变化。
- **P2.3**：label-to-target 与 compute-to-target 的前沿不重合；长序列任务中二者差异更大。
- **P2.4**：family split 下替代边界更保守，random split 会高估替代率。
- **P2.5**：参考 target 从 fixed-best 改为 tuned-best 后，前沿整体向候选方向不利侧移动。

### 判定与停止规则

- 若交互在控制 LR/batch/early stopping 后仍跨任务重复，Q2 获得支持。
- 若全部差异被 LR 或优化器解释，转向“优化感知的替代边界”，不再声称独立策略效应。

---

## Q3. 为什么发生或不发生替代？

### 当前回答

**机制不能被单一因素解释。** 至少需要同时区分：优化可达性、低秩表达上限、正则化/retention、预训练知识调用和任务信号阈值。E1/F/G 的描述性交互不能直接写成因果机制。

### 依据

- **W-ILLUSION**：LoRA 与 Full-FT 的谱结构不同，intruder dimensions 与遗忘相关。
- **W-OAD**：遗忘也可能由 update magnitude/direction geometry 解释，而不只是 LoRA 特有机制。
- **W-QLORA**：rank 增加提升 acquisition，但损害 retention，形成可测前沿。
- **W-OPTIM**：Full-FT 的失败可能来自优化器而非参数化。
- **W-SUBSET / W-THEORY**：PEFT 存在表达容量上限；低秩任务偏移则可能有利于 LoRA。
- **W-ROUTING**：endpoint compressibility 不足以解释任务差异，优化轨迹和 task-score sensitivity 可能更关键。
- **INT-G**：任务条件化交互与“多机制共同作用”一致，但不能识别单一机制。

### 缺口

1. 没有 RNA-LM 的训练动力学、LR 响应面、梯度范数和 validation-gap 同步记录。
2. 没有表示漂移、retention、预训练分布恢复和低秩秩谱探针。
3. 没有机制干预实验，例如 rank、update scaling、optimizer routing。
4. 没有预训练暴露度/家族泄漏的定量分解。
5. 没有把机制指标与 frontier 位置做 out-of-sample 关联。

### 竞争性解释

- **优化假说**：PEFT 只是更容易训练，Full-FT 在相同预算下欠优化。
- **容量假说**：复杂任务需要 Full-FT 的高秩更新。
- **正则化假说**：PEFT 的隐式正则化降低过拟合、改善 retention。
- **任务信号假说**：低信号任务本身无法定义稳定 target。
- **数据假说**：n、split、预训练重叠和顺序解释表面机制。
- **指标假说**：near-match 对某些指标不敏感，导致机制误判。

### 可检验预测

- **P3.1 优化可达性**：若为优化主导，Full-FT 在扩大 LR/step 预算或更换 optimizer 后应追上 PEFT，且学习曲线形状相似。
- **P3.2 表达容量**：若为容量主导，增加 LoRA rank 应缩小差距；在 high-rank 仍不替代的任务中，Full-FT 应保留独特更新方向。
- **P3.3 正则化/retention**：若为 retention 主导，PEFT 替代成功 task 的预训练分布恢复应更好，但 acquisition 可能更低。
- **P3.4 任务信号**：low-signal task 的 crossing 应高度 seed-sensitive，且机制指标无法稳定预测 frontier。
- **P3.5 update geometry**：update energy/OAD 类指标应同时预测 LoRA 与 Full-FT 的 retention，而非只解释 LoRA。

### 判定与停止规则

- 至少两个相互竞争的机制预测应被实验区分；若所有机制指标都与 frontier 无关，停止机制主张，只报告描述性边界。
- 不允许把一次显著交互或一个谱分析直接写成“机制证明”。

---

## Q4. 决策规则能否泛化？

### 当前回答

**这是一个可形成方法贡献的方向，但当前尚未证明。** 简单规则（固定 LoRA、最大模型 PEFT、最小模型 Full）可能已很强；新规则必须在 leave-one-task-out、leave-one-family-out 和外部 RNA 任务上稳定接近 oracle，并明确资源约束。

### 依据

- **W-AUTOPEFT**：自动配置搜索已在 NLP 中产生可迁移的 Pareto 配置，说明“配置决策”本身不是新问题。
- **W-ROUTING**：梯度引导的 LoRA/Full routing 可在多个模型/任务上接近较优静态基线。
- **W-ONEMODEL**：13 模型、5 家族、8 数据集的策略选择表明 operational default 与 routing 很重要。
- **W-DATAEFF**：30 任务上的 data-efficiency 预测说明 label-budget 决策可被建模，但也占用了通用方法空间。
- **INT-E1/F/G**：提供了任务异质性、协议依赖和 seed 不稳定性的内部动机。

### 缺口

1. 没有预先声明的输入特征，例如 task signal、split、sequence length、n、scale gap、LR sensitivity、resource budget。
2. 没有 leave-one-task-out / leave-one-family-out 的严格切分。
3. 没有外部 RNAGym 或第二家族任务的真正 held-out 验证。
4. 没有与固定 LoRA、固定 Full、最大模型 PEFT、最小模型 Full、随机/经验规则的公平比较。
5. 没有决策 regret、near-best rate、budget violation rate 和校准度指标。

### 竞争性解释

- 规则可能只记住任务名称或模型家族。
- 收益可能来自选择了更大模型，而非策略选择。
- 在宽松预算下所有方法都接近 oracle，规则看似有效。
- 随机 split 的泄漏可能让规则高估泛化。
- 搜索/调参预算本身可能不公平。

### 可检验预测

- **P4.1**：预注册规则在 leave-one-family-out 下的 near-best rate 将高于固定 LoRA 和固定 Full。
- **P4.2**：在外部 RNAGym/第二家族任务上，规则仍保持较低 budget violation，但绝对性能可能下降。
- **P4.3**：规则收益主要来自低标签/低算力预算区；宽松预算下与简单基线差异缩小。
- **P4.4**：若规则只在 random split 有效、family split 失效，则说明其利用泄漏而非可迁移信号。

### 判定与停止规则

- 预设最低门槛：held-out near-best rate 相对最佳简单基线有实际显著提升，且 budget violation 不增加；报告效应量和不确定性，不只报 p 值。
- 若规则不能超过固定基线，放弃“通用决策规则”主张，保留为 RNA 资源适配案例研究。

---

## 总结：条件性 GO，但必须收窄

**GO 的条件：**

1. 两个以上 RNA 模型家族、三个以上尺度；
2. 对称 tuned LR 与统一训练/选点语境；
3. 同时测量标签与实测算力，而非只看参数；
4. 预注册替代事件、右删失、near-match/TOST 和排除规则；
5. 机制诊断与外部 held-out 决策规则。

**NO-GO / 转向条件：**

- 若对称 LR 后替代消失：转向优化感知的资源适配，不宣称策略替代。
- 若只有一个家族成立：只能做 preliminary case study，不能作为独立论文主线。
- 若 compute-to-target 无优势：放弃“算力替代”，只保留标签效率，并重新评估创新性。
- 若决策规则不胜过简单基线：放弃通用 routing/decision 主张。
- 若机制无法与竞争性解释区分：只报告边界，不写因果机制。

**最终独立切口：**

> 在多家族 RNA-LM 上，建立协议对称、标签与算力联合约束、可跨任务/家族验证的模型—策略替代前沿，并解释其任务条件化边界。
