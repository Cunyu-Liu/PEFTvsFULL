# RNA-LM 资源感知适配与模型替代前沿：任务分解（TASKS）

> 版本：v0.3（2026-12-07）  
> 用法：`[ ]` 待办；完成后勾选并留下证据路径。任何设计变更先写进 spec，再执行。

## T0. 立项与检索设计

- [x] T0.1 建立独立课题目录与 `spec.md` / `tasks.md` / `checklist.md`。
- [x] T0.2 明确四问：替代存在性、边界决定因素、机制、决策规则泛化。
- [x] T0.3 明确与当前 `RNA_LM_微调策略评测` 的边界：E1/F/G 只作 preliminary case study。
- [x] T0.4 冻结检索查询词、数据库、时间范围与纳入/排除标准。证据：`literature/search_log_20261207.md`。
- [x] T0.5 记录检索日期、覆盖范围、API/网站限制与未覆盖来源。证据：`literature/search_log_20261207.json`、`literature/search_log_supplementary_20261207.json`。

## T1. 系统文献、代码与数据检索

- [x] T1.1 通用 LLM：PEFT vs Full、model substitution、compute/label efficiency、scaling laws。
- [x] T1.2 视觉/蛋白：跨模型规模与适配策略的替代前沿、数据效率、PEFT 表达上限。
- [x] T1.3 RNA：RiNALMo、RNA-FM、ERNIE-RNA、BEACON、RNAGym、SpliceBERT 等微调/PEFT 工作。
- [x] T1.4 代码：PEFT 库、LoRA/DoRA/IA3 实现、RNA-LM 评测仓库、benchmark 脚本。核心仓库已核验；完整许可证审计见 T4.6。
- [x] T1.5 数据：RNA 任务集、split、模型 checkpoint、标签预算与资源记录可用性。核心资产已核验；逐数据集许可证见 T4.6。
- [x] T1.6 优先标记最可能否定创新性的工作，而非只收集支持性论文。证据：`literature/evidence_matrix_20261207.csv`。

## T2. 证据矩阵与创新性审计

- [x] T2.1 建立 `literature/evidence_matrix_20261207.csv`（29 行，20 列）。
- [x] T2.2 按 question/data/mechanism/task/evaluation/evidence 六维比较最接近工作。
- [x] T2.3 明确已有工作完成了什么、仍缺什么、哪些只是声称而非证据。
- [x] T2.4 列出竞争性解释：规模、LR、batch、early stopping、数据顺序、任务信号、retention。
- [x] T2.5 形成“创新性杀手”清单与转向规则。证据：`spec.md` 第 6 节。

## T3. 四问逐条回答

- [x] T3.1 Q1 替代是否存在：依据、缺口、竞争性解释、可检验预测。
- [x] T3.2 Q2 边界决定因素：依据、缺口、竞争性解释、可检验预测。
- [x] T3.3 Q3 机制：依据、缺口、竞争性解释、可检验预测。
- [x] T3.4 Q4 决策规则泛化：依据、缺口、竞争性解释、可检验预测。
- [x] T3.5 汇总可证伪假设与停止/转向规则。证据：`four_questions_20261207.md`。

## T4. 预注册与实验设计

- [x] T4.1 冻结模型尺度、模型家族、任务、split、种子与 LR 网格。
- [x] T4.2 冻结估计目标：label/compute-to-target、Pareto、right-censoring、near-match/TOST。
- [x] T4.3 冻结主要对比、排除规则、低信号处理与多重比较。
- [x] T4.4 复用当前 E1/F/G 资产，列出不重复运行格；归档 tuned 参考表。
- [x] T4.5 新增实验预算与双机排期。证据：`execution_schedule_20261207.md`、`queue_plan_20261207.csv`。
- [x] T4.6 逐数据集/模型许可证、再分发、引用与数据协议审计；公开 release blocker 已记录。证据：`asset_license_audit_20261207.md`、`core_dataset_license_audit_20261207.csv`。
- [x] T4.7 预注册文档时间戳、SHA 与只读归档。证据：`preregistration_freeze_verification_20261207.json`。

## T5. 执行与交付

- [x] T5.0 D0 独立队列部署与 GPU dry-run；两个 micro dry-run 收敛、proof PASS、主机非正式导入、重复提交 exit 75。证据：`docs/stage0_readiness_20261207.md`、`docs/deployment_20261207.md`。
- [x] T5.0.1 S0 120 格 RNA-Sc LR 校准闭合：120/120 CONVERGED、0 发散、40/40 key 选定（validation-only，无 test 泄漏）。双机分区（辅机 72 小模型 + 主机 48 个 300M），canonical 聚合选表 `queue/rnasc_lr_selection_20261207.json`。SSP 超时 86400s 校准、Full SSP 300M heavy 饥饿修复（gate 11000）、显存占满并发校准见 docs/amendment_20261209_*.md / amendment_20261210_gpu_fill_concurrency.md。
- [x] T5.0.2 808 格定稿（pending_lr_jobs=0，discover n_jobs=808/n_invalid=0，SHA 8a3c076b）；S1/S2 已在双机启动（阶段依赖 S0 闭合满足，120 S0 result 回灌双机 training artifacts）。
- [ ] T5.1 新实验训练与独立 proof。
- [ ] T5.2 替代前沿、任务条件化替代图、机制诊断与决策规则。
- [ ] T5.3 leave-one-task/family-out 与外部验证。
- [ ] T5.4 论文、补充材料、代码/数据可用性与复现包。

## T6. 每轮检查

- [ ] T6.1 每格 result+ledger+proof 三重对账。
- [ ] T6.2 图、表、正文数字绑定 canonical source 与 SHA。
- [ ] T6.3 共享 GPU wall-time 只作探索性描述，除非有受控计时。
- [ ] T6.4 未完成项不得写成结论；竞争性解释与转向条件保留。
- [ ] T6.5 新文件、日志、临时输出在交付前清理或归档。

## 验收门槛

- 每个数字可回溯到 canonical source。
- 每格 result+ledger+proof 三重对账。
- 所有强断言有跨任务/跨模型家族/held-out 证据。
- 未完成项不得写成结论；负结果与竞争性解释必须保留。
- 若对称 LR 后替代消失、仅单家族成立或决策规则不胜过简单基线，按 spec 第 6 节转向，不包装成负结果。

## 决策记录

### 2026-12-07 / v0.2

- 广域检索：473 raw / 460 dedup；Semantic Scholar 429、Europe PMC 503 已记录。
- 证据矩阵：29 行；20 个 high-threat、8 个 medium-threat、1 个 low-threat。
- 结论：通用 PEFT 资源效率空间拥挤；独立切口收窄为 RNA-LM 多家族、多尺度、协议对称的标签—算力联合替代前沿。

### 2026-12-07 / v0.3

- 预注册 v1.0 已冻结：4 核心任务、2 splits、5 seeds、6 comparisons、808 jobs。
- 双机角色确定：辅机训练/checkpoint，主机 canonical/proof/最终同步；新 bulk artifact 不写共享 `/teams`。
- 许可证审计完成：RiNALMo/RNAGym 权重或数据 CC BY 4.0；核心 BEACON 任务上游条款已逐项记录；公开 release blocker 保留。
- 模型 loader smoke test：RiNALMo-micro、RNA-FM、ERNIE-RNA、SpliceBERT、RNA-Sc-30M 全部通过。
- D0：808 格确定性队列、独立显存门控 scheduler、辅机→主机小文件同步 watcher、独立 test-only proof 已部署；静态/合成自检通过，Git 基线 `0cdf5ab`（主分支）与 `c52801e`（辅机分支）已推送。
- 下一步：等待辅机显存门控，完成 2 个 GPU dry-run；通过后启动 S0 RNA-Sc LR 校准。
