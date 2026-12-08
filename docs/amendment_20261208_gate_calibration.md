# 显存门限实测校准修订（2026-12-08）

- 性质：执行参数校准，不改变科学问题、模型、任务、split、seed、LR 网格、估计目标或成功标准。
- 依据：项目要求按模型/策略/序列长度重新标定显存门限，不直接沿用旧 E1 门限。

## 实测证据

| 模型/策略/任务 | peak_mem_mb | 来源 |
|---|---:|---|
| RNA-Sc-100M Full / modification / family | 1942.5 | S0 首格 |
| RNA-Sc-100M Full / crispr-off-target | 1766.5 | S0 已完成格 |
| RNA-Sc-100M LoRA / crispr-off-target | 729.9 | S0 已完成格 |
| RNA-Sc-30M Full / modification micro dry-run | 651.5 | D0 micro dry-run |

## 校准决定

- `small_30M_100M_micro`（RNA-Sc-30M/100M、RiNALMo-micro）formal gate 从 8000 MiB 降至 **4000 MiB**。
- `medium_mega_RNA-FM_ERNIE` 保持 12000 MiB。
- `large_300M_650M` 保持 20000 MiB。
- scheduler 的 formal margin 保持 **2048 MiB** 不变；小模型实际准入线为 4000+2048=6048 MiB。
- 300M/650M 仍按 20000+2048 MiB 准入。

校准后小模型门限仍约为实测峰值的 2 倍，并保留 2GB 余量；不会降低对其他项目显存波动的保护。若后续实测峰值超过 3000 MiB，应暂停并重新评估门限。
