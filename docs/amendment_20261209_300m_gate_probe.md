# Amendment 2026-12-09：RNA-Sc-300M 显存门限实测校准 probe（基础设施）

## 问题

- S0 中 RNA-Sc-300M 的 48 格（24 Full + 24 LoRA）formal gate=20000 MiB，准入线 20000+2048=22048 MiB。
- 辅机为共享 GPU：RARESeq（4×3250 MiB，12-07 起）与 lucaone 项目（train_family_resnet 约 13.9→16.9 GB，
  另 5.4 GB 进程）长期占用。实测外部占用常达 13–22 GB，空闲 rarely ≥22 GB。
- 后果：300M 格在现行 gate 下几乎无法准入，S0 后 48 格饿死，阻塞 S0 闭合与全部下游阶段。
- 旧项目 ledger 无 RNA-Sc-300M 峰值记录（已检索 `/root/rna-ft-eval/ledger.jsonl`，无 300M 条目），
  无法直接沿用历史实测。

## 依据与估计

- 同家族实测锚点：RNA-Sc-100M（91.6M 参数）Full modification/crispr 峰值 1766–1942 MiB，
  LoRA crispr 729.9 MiB（batch 8）。显存 ≈ 参数×约12 bytes（bf16 权重+梯度+Adam）+ 激活。
- 300M（302.1M 参数）按约 3.3× 参数估计 Full 峰值约 5–6 GB、LoRA 约 2–3 GB；
  20000 MiB gate 约为估计峰值的 3–4 倍，过度保守。但**估计不能代替实测**，需 probe 确认。

## 处置（probe，非正式格）

- 新增 `queue/probe300_jobs_20261209.json`：2 个 dryrun 阶段 probe 格
  （300M Full lr1e-4 + 300M LoRA lr1e-3，modification/random/seed17/n1000，bestval 收敛协议，
  与 S0 同口径以覆盖 train+val+test 真实峰值）。
- probe gate=12000 MiB（≥HEAVY_GATE_MB → heavy → 独占准入，无本项目/外部活动时才运行，
  杜绝 probe 期间 OOM）；dryrun margin=512 MiB；out_suffix `_ra_probe300`，
  out_root `/root/rna_resource_adaptation/probe300`。
- 独立 worker-id 3（poll 300s，max-cells 2）运行 probe 队列；与 wc supervisor 的 worker 0/1/2
  共享 admission flock 与 RID flock，显存安全不变；不触碰其他项目进程。
- discover 校验：n_jobs=2, n_invalid=0。

## 校准规则（probe 完成后执行）

- 读取 probe result 的 `peak_mem_mb`（Full 与 LoRA 分别）。
- 仿 2026-12-08 小模型校准：formal gate 取实测峰值约 2 倍并保留 2048 MiB margin；
  例如若 Full 峰值≈5 GB → gate 10000–12000；LoRA 峰值≈2.5 GB → gate 6000。
  300M Full/LoRA 可分别设 gate（queue generator 的 CALIBRATED_GATES_MB 按 model+strategy 细化）。
- 修订 `scripts/generate_queue_20261207.py` 与受影响队列格 gate，重生成 S0/S1/S2 的 300M 格，
  记录修订前后 SHA；不改变模型/任务/split/seed/LR/估计目标/成功标准。
- **实现要点（已研读代码）**：现行 `gate_for(model, prereg)` 仅按 model 分组，
  `large_300M_650M` 组同时含 RNA-Sc-300M 与 RiNALMo-650M。校准时**必须只降 RNA-Sc-300M，
  不得连带降低 RiNALMo-650M**（650M 参数约 2× 于 300M，峰值更高，保留 20000）。
  做法：新增 `GATE_OVERRIDES_MB[(model, strategy)]` 覆盖表，`gate_for` 增加 strategy 参数优先查覆盖表，
  调用处（约 line 265）与自测（约 line 458）同步传 strategy；Full/LoRA 可分别设 gate。
- 若 probe 峰值 unexpectedly 高（>10 GB），保留 20000 gate 并改为等待自然窗口，不强行降 gate。

## 边界

- 这是执行参数校准，与 2026-12-08 gate 校准同类；不改预注册科学协议。
- probe 格为 dryrun 阶段，同步到主机时 canonical_accepted=false，不进入正式 S0 计数。
- 不抢占、不停止 RARESeq/lucaone 等其他项目；probe 仅在 GPU 空闲窗口独占运行。

## 实测进展（持续更新）

- 2026-12-09T14:52Z：并行操作者已跑一个 300M **LoRA** SSP smoke probe
  （`ft_rnasc300m_secondarystructure_lora_s17_random_smoke_lr1e-05_pairalign_e3200_bestval_v1_ra_probe300`，
  n_train=24、2 epochs、150.5s、CONVERGED），**peak_mem_mb=2348.1**。
  SSP 是显存最重任务（pairalign 候选对），该值可作 300M LoRA 峰值的保守上界 → LoRA formal gate 约 6000 MiB 足够。
- 本会话 probe 队列（modification Full+LoRA，n1000）完好未被覆盖；**300M Full 峰值仍待实测**
  （probe worker-id 3 等 GPU 窗口）。Full 峰值确认前不降 Full gate。
- 当前 GPU 被 lucaone 进程独占约 30.6 GB（空闲约 1.4 GB），本项目训练与 probe 均门控等待，不抢占。