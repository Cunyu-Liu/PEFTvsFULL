# Preliminary 5 种子稳健性（2026-12-16，S3 部分 110/128）

> 状态：**preliminary**，S3 确认种子未闭合（110/128），C1/C2 确认参考缺失。不作最终结论；S3 闭合 + 确认参考补齐后重跑。

## 管线
- `scripts/build_label_curves_5seed_20261216.py`：S1+S2+S3，478 CONVERGED（S3 闭合后 496）。
- `scripts/build_frontier_5seed_20261216.py`：SEEDS [17,29,43,101,127]，修正分母（真实全量 N）。
- 输出：`analysis_canonical_5seed/`（主机）；本目录快照 frontier/substitution_events/stats_output。

## 事件（160 = 32 单元 × 5 种子）
- 41 REACHED / 70 RIGHT_CENSORED / 32 PENDING_REFERENCE / 17 PENDING_CANDIDATE。

## Preliminary Holm（确证单元，低信号剔除）
**6 核心单元稳定显著**（与 3 种子一致）：
- C1 modification family（0.00405）/ random（0.00678）
- C1 SSP family（0.09329）/ random（0.09264）
- C2 SSP family（0.09329）
- C3 modification random（0.00329，跨家族）

新增 **C3 SSP family（0.27133）但仅 1 确认种子**（nconf=1，脆弱）——待 S3 闭合 firm up，暂不作结论。

## 缺口（需补）
- **C1/C2 确认种子 101/127 的 RiNALMo 参考缺失**：tuned 参考表 `reference_targets_tuned_20261125.csv` 仅含 seed17/29/43；C1/C2 × 4 任务 × 2 split × 2 确认种子 = **32 PENDING_REFERENCE**。完整 C1/C2 5 种子确证需补跑 mega/micro Full-FT 在 101/127 的确认参考（预注册 reference_policy.confirmation_reference）。
- S3 余 18 格（17 PENDING_CANDIDATE）闭合后补齐 C3/C4 确认候选。

## 结论
核心 6 单元（3 主种子）已核实交付；5 种子 preliminary 显示其稳定。完整 5 种子确证待：① S3 闭合（128）；② C1/C2 确认参考（RiNALMo 101/127）补跑。在此之前不宣称 5 种子最终稳健性。