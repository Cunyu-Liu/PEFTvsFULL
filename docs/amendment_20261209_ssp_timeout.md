# Amendment 2026-12-09：SSP 全格 timeout 校准（基础设施，不改科学协议）

## 触发证据

- S0 格 `ft_rnasc100m_secondarystructure_full_s17_family_lr1e-05_pairalign_e31000_bestval_v1_ra_s0`
  第一次尝试 2026-12-08T21:20:12Z 启动，`timeout 21600` 于 2026-12-09T03:20:12Z 杀死（RC=124），
  此时已打印 `STOP validation_no_improvement_patience epoch=16 epochs_trained=17`，
  但尚未完成 test 评估与 result.json 落盘。
- 已闭合格实测：同任务 lr1e-4 8 epochs 用 11213.5 s、lr3e-5 10 epochs 用 13286.1 s，
  即 RNA-Sc-100M Full SSP 约 1300–1400 s/epoch；lr1e-5 需 17 epochs ≈ 22600 s > 21600 s。
- `--converge` 模式 epoch 数无上限（`valplateau.training_epochs` 返回 `itertools.count()`），
  低 LR 格收敛慢是协议内行为，不得用固定步数截断。
- SSP pairalign 的耗时由固定的 val/test 候选对规模（val 1341 序列、约 8M 候选对量级）主导，
  与 n_train 弱相关；原 `cell_timeout_seconds` 仅对 n_train>=8000 的 SSP 格放宽到 86400 s，
  S0（n_train=1000）与 S1 小预算 SSP 格全部落在 21600 s 档，300M Full（约 3 倍单 epoch 耗时）
  即使 8 epochs 也会超时。

## 变更

- `scheduler/rra_scheduler.py::cell_timeout_seconds`：凡 `module == rnafteval.finetune_ssp`
  一律使用 `SLOW_SSP_TIMEOUT_SECONDS = 86400`（24 h），不再按 n_train 区分。
- 自测新增 n_train=1000 的 SSP 格断言；其余 67 项自测不变。
- 非 SSP 任务保持 21600 s 不变；显存门控、三振隔离、冷却、proof 互斥均不变。

## 影响评估

- 这是基础设施超时护栏校准，与 2026-12-08 显存门限校准同类；
  不改变预注册的训练协议（bestval、patience=3、min_delta=0.02、LR 网格、seed、split、预算）。
- 24 h 上限对 100M 约可容纳 66 epochs、对 300M 约 22 epochs；实测收敛在 8–17 epochs。
  若未来某格合法收敛需要超过 24 h，保留 RC=124 证据并另行修订。
- 处置：终止注定超时的第二次尝试（07:03Z 启动，同样 21600 s 预算），
  将领 ledger 该 RID 重置为 pending 并注明原因，重启 worker 后以 86400 s 重新认领。
  不触碰其他项目进程；不删除任何已有 artifacts/日志。

## 验证

- 本地与辅机 scheduler 自测全部 PASS（含新增断言）。
- 重启后 `admitted` 事件 `timeout_seconds=86400`。
- 该格后续 result.json `CONVERGED` 且 result+ledger+proof 三闭环。