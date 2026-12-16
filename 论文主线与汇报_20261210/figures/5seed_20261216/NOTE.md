# 5 种子稳健性（2026-12-16，S3 128/128 闭合）

> 状态：S3 确认种子已闭合（S1 288 / S2 80 / S3 128）。5 种子 = 主种子 17/29/43 + 确认种子 101/127。S3 仅覆盖 modification + SSP 确认（lora 候选 + full 确认参考，RiNALMo mega/micro + RNA-Sc 100M/30M）。

## 管线
- `scripts/build_label_curves_5seed_20261216.py`：S1+S2+S3 → 496 CONVERGED。
- `scripts/build_frontier_5seed_20261216.py`：SEEDS [17,29,43,101,127]，修正分母（真实全量 N）；参考 = tuned(17/29/43) ∪ S2 full(RNA-Sc 5 种子) ∪ S3 full(确认参考 101/127, mod/SSP)。
- 输出：`analysis_canonical_5seed/`（主机）；本目录快照。

## 事件（160 = 32 单元 × 5 种子）
- **46 REACHED / 82 RIGHT_CENSORED / 16 PENDING_REFERENCE / 16 PENDING_CANDIDATE**。
- PENDING_REFERENCE 16 = C1/C2 mrl/crispr 确认参考未跑（S3 只含 mod/SSP）。
- PENDING_CANDIDATE 16 = C3/C4 mrl/crispr 确认候选未跑（S3 只含 mod/SSP）。

## 5 种子 Holm（确证单元，低信号剔除）
**8 单元显著（Holm<0.05）**：
| 单元 | median | 确证种子数 nconf | 达标种子 nreach |
|---|---|---|---|
| C1 modification family | 0.00405 | 2 | 5 |
| C1 modification random | 0.00678 | 3 | 3 |
| C1 SSP family | 0.09329 | 3 | 3 |
| C1 SSP random | 0.09264 | 3 | 3 |
| C2 SSP family | 0.09329 | 3 | 5 |
| C2 SSP random | 0.09264 | 1 | 4 |
| C3 modification random | 0.00329 | 1 | 1 |
| C3 SSP family | 0.27133 | 1 | 1 |

- **6 核心单元**（C1 modification/SSP、C2 SSP family、C3 modification random）在 3 主种子已核实，5 种子保持显著（部分 5/5 全达标，更稳）。
- 新增 C2 SSP random、C3 SSP family 显著，但**仅 1 个确证种子达标（nconf=1）——fragile，标注为 preliminary**，不宜作为强结论。

## 结论
核心 6 单元（3 主种子已核实、5 种子稳定）结论不变；5 种子确认新增 2 个脆弱单元（nconf=1）与较弱 CI 需谨慎。mrl/crispr 确认未在设计内（S3 只覆盖 mod/SSP）。主文以核心 6 单元 + 修正分母为准，5 种子作为稳健性佐证。