# RNA-LM 资源感知适配与模型替代前沿：检查清单（CHECKLIST）

> 版本：v0.3（2026-12-07）  
> 每轮检索、设计与实验前逐项检查；未通过项不得进入结论。

## A. 检索覆盖

- [x] A1 记录检索日期、时区、数据库/网站、查询词、时间范围与结果数量。
- [x] A2 覆盖 arXiv、bioRxiv/Europe PMC、正式期刊、Google Scholar/Crossref/Semantic Scholar 中至少三条。Europe PMC 503 与 Semantic Scholar 429 已明确记录。
- [x] A3 覆盖 GitHub、Hugging Face、数据仓库与 benchmark 代码。
- [x] A4 明确 API Token、网络、语言与访问限制；不把未检索到写成不存在。
- [x] A5 优先列出可能否定创新性的工作，并说明为何接近。

## B. 证据矩阵

- [x] B1 每篇最接近工作有 question/data/mechanism/task/evaluation/evidence 六维记录。
- [x] B2 区分实证证据、理论主张、综述转述与作者推测。
- [ ] B3 记录样本量、模型、任务、split、LR、种子、预算与统计方法。核心近邻已记录；正式实验前还需补齐逐篇细节表。
- [x] B4 记录代码、数据、checkpoint 与复现材料是否公开；未核验项明确标注。
- [x] B5 对“已完成/部分完成/未完成”给出可核验依据。

## C. 四问与可证伪性

- [x] C1 Q1 替代存在性有明确估计目标与右删失处理。
- [x] C2 Q2 边界决定因素控制规模、策略、LR、batch、early stopping 与数据顺序。
- [x] C3 Q3 机制有相互竞争的预测，不能把描述性交互写成因果。
- [x] C4 Q4 决策规则有 leave-one-task/family-out 与外部验证。
- [x] C5 每问列明依据、缺口、竞争性解释与可检验预测。
- [x] C6 预先写出什么结果会否定或迫使转向课题。

## D. 实验与统计

- [x] D1 主要对比与估计目标在实验前冻结。
- [x] D2 near-match、等价检验、多重比较与低信号规则预先声明。
- [ ] D3 每格 result+ledger+独立 proof 三重对账。
- [ ] D4 图、表、正文数字绑定 canonical source 与 SHA。
- [ ] D5 共享 GPU wall-time 只作探索性描述，除非有受控计时。

## E. 交付

- [x] E1 spec/tasks/checklist 与检索日志同步。
- [x] E2 证据矩阵、检索原始结果与脚本归档。
- [x] E3 代码、数据、模型与 split 的许可证和可用性逐项确认；未清障项已标记为 release blocker。
- [x] E4 未上传/未 release；作者、funding、competing interests 不编造。

## F. 每轮执行检查

- [x] F1 实验前确认预注册时间戳与 SHA。
- [x] F1.1 D0 队列、scheduler、sync watcher 与 proof 静态/合成自检通过；Git 基线已推送。
- [x] F1.2 真实 GPU dry-run 的 result+ledger+proof+sync 闭环。
- [ ] F1.3 S0 120 格 LR 校准闭合与 validation-only 选表；小模型显存门限校准修订已记录。
- [ ] F2 每格训练记录 result+ledger+proof。
- [ ] F3 每张图绑定 canonical source 与 SHA。
- [ ] F4 每轮结论经过至少三次独立检查：数字、口径、claim boundary。
- [ ] F5 新生成日志、临时文件在交付前清理或归档。
- [ ] F6 若触发转向规则，先更新 spec/tasks，再继续实验。
