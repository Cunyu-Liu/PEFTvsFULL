# 修正案 20261215 — 替代前沿分母修正（actual_n_reference_full_data）

## 触发
S2 全量参考 80/80 闭合（2026-12-15 04:17–04:36 UTC，canonical 总 690）。重跑 canonical 分析补全 C3/C4 时发现 `build_frontier_20261212.py` 的分母约定与预注册 estimand 不符。

## 发现（bug）
`build_frontier_20261212.py` 硬编码 `FULL_N = 20000`，并以 `requested_n == 20000` 匹配 S2 全量参考。但：

- S2 全量参考格用 `n_train=0` 哨兵＝**各任务真实全量数据**，result.json 的 `actual_n` 记录真实全量 N（按任务/切分变化），并非 20000。
- 因此 `s2ref` 匹配为空 → **C3/C4 全部 48 事件 PENDING_REFERENCE**，无法计算。
- 同一硬编码 20000 也用作 C1/C2 的分母，与真实全量 N 不符，导致 C1/C2 比值量级被错误缩放。

## 证据
- 参考 run `ft_rinalmomega_modification_full_s17_random_e31000_lr1e-05_bestval_v1` 的 `split_evidence.json`：`input_rows.train = 304661`（modification random 全量训练集）。
- S2 label_curves 中 modification random `actual_n = 304117`（304661 去重后），与全量一致。
- 预注册 `preregistration_20261207.json`：
  - primary estimand = `actual_n_ratio = actual_n_candidate_to_reference / actual_n_reference_full_data`（分母为参考**真实全量 N**，非常数）。
  - reference_policy：C1/C2 用归档 tuned 表“at full training data”；C3/C4 “run RNA-Sc-30M/100M Full-FT at full training data”。两者均为全量训练数据。
- 全量 N 是数据集属性（同一任务/切分跨模型家族共享），故适用于 C1–C4。

### 各 (task, split) 真实全量 N（S2 actual_n）
| task | split | full-data N |
|---|---|---|
| crispr-off-target | family | 14251 |
| crispr-off-target | random | 13039 |
| modification | family | 247110 |
| modification | random | 304117 |
| mrl | family | 73217 |
| mrl | random | 76319 |
| secondary-structure | family | 10719 |
| secondary-structure | random | 10794 |

## 修正
`scripts/build_frontier_corrected_20261215.py`（主机）：
1. S2 参考按 `(model, task, split, seed)` 匹配，**去掉 `requested_n==20000` 过滤**，同时取 `test_value` 与 `actual_n`。
2. 分母 = `task_full_n[(task, split)]`（S2 actual_n），对 C1–C4 统一使用各参考真实全量 N。
3. crossing_n / 包络敏感性 / near-match 0.02 / 右删失不填补 / 低信号仅描述 —— 方法学其余部分不变。
输出至 `analysis_canonical_corrected/`（诊断，未覆盖已验证 `analysis_canonical/`）。

## 影响（修正版 vs 旧 20000 版）
- 事件状态：旧 26 REACHED / 22 RIGHT_CENSORED / 48 PENDING → **新 40 REACHED / 56 RIGHT_CENSORED / 0 PENDING**。C3/C4 解锁（C3：crispr 3/3、modification random 1/3、SSP random 1/3 达标，余右删失；C4：crispr 3/3 达标，余右删失）。
- Holm 确证（3 主种子，bootstrap 20000，低信号剔除）：**6 单元显著**（Holm<0.05）：
  - C1 modification family（median 0.00405）
  - C1 modification random（0.00678，CI 0.00329–0.00707）
  - C1 secondary-structure family（0.09329）
  - C1 secondary-structure random（0.09264）
  - C2 secondary-structure family（0.09329）
  - **C3 modification random（0.00329）— 新增，RNA-Sc 家族跨家族重复，强化 H1**
- 与旧版相同的 5 个 C1/C2 显著单元（modification + SSP）定性结论不变；比值量级按真实全量 N 修正（modification 0.004–0.007，旧 0.05–0.103；SSP ~0.093，旧 0.05）。
- 定性头条结论**稳健且被强化**：替代任务条件化（modification/SSP 节省、mrl 右删失、crispr 低信号仅描述），并新增 RNA-Sc 家族重复证据。

## 状态与建议
- 修正版分析已计算并拉回本地 `论文主线与汇报_20261210/figures/corrected_20261215/`（frontier/substitution_events/label_curves）。
- 该修正改动头条比值数值（虽定性结论稳健），属方法论 amendment。**建议采纳修正版**（更忠实于预注册 estimand，且补全 C3/C4、新增跨家族重复）。
- 待用户确认后：以修正版替换 canonical 分析 → 重绘 fig2_frontier（去 C3/C4 PENDING）→ 跑 stats/verify → 更新 PPT 第 12/14/15 页与 Results 草稿 → 推送。
- 3 主种子为初步 CI；S3 确认种子 101/127 闭合后扩到 5 种子稳健性。

## 复现
```
# 主机
python scripts/build_label_curves_20261212.py        # 368 CONVERGED (S1 288 + S2 80)
python scripts/build_frontier_corrected_20261215.py  # 40 REACHED / 56 CENSORED / 0 PENDING
python /tmp/stats_corrected.py                       # 6 Holm-significant units
```