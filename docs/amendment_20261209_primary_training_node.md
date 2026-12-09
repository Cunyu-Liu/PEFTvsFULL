# Amendment 2026-12-09：主机 :29375 启用为第二训练节点（300M 分区）

## 触发

- 用户指示改用主服务器 `ssh -p 29375`。辅机 :29874 GPU 被外部 lucaone 项目独占约 30.6 GB
  （空闲约 1.4 GB），本项目训练与 probe 全部门控暂停；S0 卡在 41/120。
- 主机 :29375（hostname ZDLg6Y）RTX 5090 32 GB，空闲约 23.8 GB（外部 RARESeq/codonflow 仅占约 8 GB），
  可容纳 300M 格（gate 20000 + margin 2048 = 22048 MiB ≤ 23.8 GB）。
- 数据与权重均在共享 `/teams`，主机可直接访问：
  数据 `/teams/.../liucunyu/rna-ft-eval/runtime/px1_20261118_v2/data`，
  RNA-Sc 权重 `/teams/.../liucunyu/rna-sc-p2/weights`。

## 部署（已验证）

- 主机已有 `runner/rnafteval`，其 ledger.py/finetune_ssp.py/finetune_base.py 与辅机 `code/` 逐文件 SHA 一致
  （已含 ledger 隔离与 SSP out-suffix 补丁）；建 `code -> runner` 符号链接满足 scheduler PYTHONPATH。
- 建 `/root/rna-sc/runs -> /teams/.../rna-sc-p2/weights`（RNA-Sc loader）。
- 部署修复版 scheduler（SHA `951419c2…`，含 SSP 86400s + A1 gate-based heavy），主机 selftest 75 项 PASS。
- **存储根放共享盘**：`RRA_STORAGE_ROOT=/teams/.../liucunyu/rna-resource-adaptation-primary`
  （主机根盘仅余 16 GB < scheduler MIN_ROOT_FREE_GB=100；共享盘余 431 GB，disk_usage(STORAGE_ROOT) 守卫通过）。
  artifacts/ledger/scheduler_state 均在该目录；bulk checkpoint 写共享盘项目 subdir，监控余量，不写满。
- 主机训练队列 `queue/s0_300m_primary_jobs_20261209.json` = S0 的 48 个 RNA-Sc-300M 格
  （Full/LoRA × 4 任务 × 2 split × 3 LR，gate 20000）。discover：48 jobs，0 invalid，gpu_free 23766，root_free 431。
- worker-id 0（poll 300，max-cells 48）已启动；首格 `ft_rnasc300m_crisprofftarget_full_s17_family_e31000_lr0.0001_bestval_v1_ra_s0`
  真实 GPU 训练（data train1000/val2250/test1933，epoch0→1 loss 下降），**实测 300M Full crispr 峰值约 6498 MiB**。
- 主机 `rra_sync.py --watch`（runs-root/ledger 指向主机 storage，bridge 默认）与
  `rra_proof_watch.py --watch`（roots/ledger/scheduler-state-dir 指向主机 storage，与训练共享 admission lock）已启动。
  结果经 bridge → 主机 canonical watcher 导入，与辅机结果同一 canonical 管线。

## 分区与防重复

- 主机专跑 S0 的 48 个 300M 格；辅机继续 30M/100M 小模型格（其 GPU 释放后）。按模型尺度分区，当前不重叠。
- **分区已强制执行（2026-12-09T16:16Z）**：辅机 GPU 释放（lucaone 退出，空闲 26.8GB）后，为防止辅机重跑主机负责的 300M 格，已从辅机 `queue/jobs_20261207.json` 移除 48 个 S0 RNA-Sc-300M 格（备份 `jobs_20261207.json.bak_pre300mpartition_20261209`）。辅机 S0 现为 72 小模型格；discover n_jobs=414、n_invalid=348（PENDING_S0 不变）。wc worker 每轮重载队列即生效。
- **S0 闭合定稿时**：generate_queue 会重生成含 S0 300M 的队列；届时将主机 48 个 300M done 格的 result+ledger 回灌辅机 S0 artifact root/ledger，使辅机 cell_done 跳过，避免重复训练。
- canonical watcher 按 RID 去重，bridge 按 RID 分包，双机 sync 写不相交 RID 包，sync_report 仅观测计数。
- **S0 闭合选 LR 用 canonical 聚合**：已验证 `select_rnasc_lr_20261207.py --s0-root /home/cunyuliu/rna-resource-adaptation/results --ledger /home/cunyuliu/rna-resource-adaptation/ledger.jsonl --allow-partial` 正确读取双机汇入 canonical 的结果（当前 41 converged、13/40 key selected）。主机 300M 格 sync 入 canonical 后自动被选表器纳入，无需手动合并双机 artifacts。S0 闭合后正式选表即用此 canonical 路径。

## 300M gate 校准证据

- 主机实测 300M Full crispr 峰值 ≈ 6.5 GB（gate 20000 约 3× 冗余）。
- 辅机若要在其 GPU 上跑 300M，可据实测把 RNA-Sc-300M Full gate 校准至约 12000–13000（2× 峰值），
  LoRA 据 SSP smoke 峰值 2348 MiB 校准至约 6000；**只降 RNA-Sc-300M，不降 RiNALMo-650M**。
- 主机当前空闲足够，300M 格按 gate 20000 直接运行，无需先降 gate。

## 边界

- 不改预注册科学协议（模型/任务/split/seed/LR/bestval/patience/min_delta/估计目标/成功标准）。
- 不抢占其他项目（RARESeq/codonflow/lucaone）；显存门控 + admission flock + 5s 复检不变。
- 主机原 canonical/proof/最终同步角色保留；新增训练角色与 canonical 角色共存，storage 分离。