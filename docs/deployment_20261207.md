# 双机部署与运行手册（2026-12-07）

## 目录

- 辅机项目：`/home/cunyuliu/rna-resource-adaptation`
- 辅机独立 runner：`/home/cunyuliu/rna-resource-adaptation/code`
- 辅机 artifact/ledger：`/root/rna_resource_adaptation/{artifacts,ledger.jsonl,scheduler_state}`
- 主机 canonical：`/home/cunyuliu/rna-resource-adaptation`
- 共享小文件桥：`/teams/HoulabData_1788502323/liucunyu/rna-resource-adaptation/bridge`

## 环境变量

```bash
export PYTHONPATH=/home/cunyuliu/rna-resource-adaptation/code:/root/rnaft/pypath:/home/cunyuliu/rna-sc
export HF_HOME=/root/hf_home
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RNAFT_ARTIFACT_ROOT=/root/rna_resource_adaptation/artifacts
export RNAFT_LEDGER_PATH=/root/rna_resource_adaptation/ledger.jsonl
```

Python 固定使用 `/home/cunyuliu/llr_env/bin/python`。

## 辅机命令

```bash
cd /home/cunyuliu/rna-resource-adaptation
PY=/home/cunyuliu/llr_env/bin/python

# 只读盘点
$PY scheduler/rra_scheduler.py discover

# 单 worker；poll-seconds 必须为 300
# D0 共享 GPU 紧张时使用 micro 队列；正式 S0 使用 queue/jobs_20261207.json
RRA_QUEUE_PATH=/home/cunyuliu/rna-resource-adaptation/queue/dryrun_micro_jobs_20261207.json \
  $PY scheduler/rra_scheduler.py worker --worker-id 0 --poll-seconds 300 --max-cells 2

# 或 supervisor
bash scheduler/rra_supervisor.sh start
bash scheduler/rra_supervisor.sh status

# 小文件同步
$PY sync/rra_sync.py --once
$PY sync/rra_sync.py --watch --interval 300

# 独立 proof（GPU 空闲时）
$PY proof/rra_proof.py --run-dir <run-dir> --output-dir <proof-dir> \
  --device cuda:0 --ledger /root/rna_resource_adaptation/ledger.jsonl

# 串行补齐 proof；与训练 scheduler 通过 admission.lock + proof_active.json 程序级互斥
$PY proof/rra_proof_watch.py --watch --device cuda:0 \
  --ledger /root/rna_resource_adaptation/ledger.jsonl \
  --scheduler-state-dir /root/rna_resource_adaptation/scheduler_state
```

## 主机命令

```bash
cd /home/cunyuliu/rna-resource-adaptation
PY=/home/cunyuliu/llr_env/bin/python
$PY sync/rra_primary_watch.py --once
$PY sync/rra_primary_watch.py --watch --interval 300
```

## 每日状态

```bash
# 辅机
$PY scripts/daily_status_20261207.py --role secondary \
  --base-dir /root/rna_resource_adaptation \
  --project-dir /home/cunyuliu/rna-resource-adaptation \
  --queue /home/cunyuliu/rna-resource-adaptation/queue/s0_jobs_20261207.json

# 主机
$PY scripts/daily_status_20261207.py --role primary \
  --base-dir /home/cunyuliu/rna-resource-adaptation \
  --project-dir /home/cunyuliu/rna-resource-adaptation
```

输出为 `<base>/daily/<UTC日期>/` 下的 `progress.json`、`ledger_slice.jsonl`、`proof_status.json`、`sync_manifest.json`、`daily_note.md`。实验前缺失 ledger/artifacts 视为空状态；损坏 JSON 仍 fail-closed。

## S0 闭合与队列定稿

仅当 S0 ledger 中 120 个 `_ra_s0` run 全部 `done` 且 result 均为 `CONVERGED` 后执行：

```bash
cd /home/cunyuliu/rna-resource-adaptation
PY=/home/cunyuliu/llr_env/bin/python

$PY scripts/select_rnasc_lr_20261207.py \
  --queue queue/s0_jobs_20261207.json \
  --s0-root /root/rna_resource_adaptation/artifacts \
  --ledger /root/rna_resource_adaptation/ledger.jsonl \
  --out-dir queue

$PY scripts/generate_queue_20261207.py \
  --s0-lr-table queue/rnasc_lr_selection_20261207.json

RRA_QUEUE_PATH=$PWD/queue/jobs_20261207.json \
  $PY scheduler/rra_scheduler.py discover
```

验收：selector 输出 40/40 selected；generator 输出 `pending_lr_jobs=0`；discover 输出 `n_jobs=808, n_invalid=0`。任一条件失败不得启动 S1/S2。

## Dry-run 验收

1. `discover` 显示 S0=120 可解析，pending 后续格被 fail-closed。
2. smoke job 必须使用 GPU；日志记录 CUDA、GPU 名称、PID、峰值显存。
3. run 目录必须含 `result.json`、`job.json`、`log.txt`，收敛时含 `best.ckpt`、`plateau.json`、`split_evidence.json`。
4. 同一 run 重复提交返回 exit 75，不重复训练。
5. `rra_sync.py` 只同步小文件，manifest SHA 可回读；best.ckpt 不出辅机。
6. 主机 watcher 导入后 canonical 目录无 foreign RID；磁盘低于 5 GB 自动暂停。
7. `rra_proof.py` 对 dry-run 生成独立预测与 proof.json；只有 PASS 才进入 canonical。

## 回滚与安全边界

- 不回滚或删除旧项目 `/home/cunyuliu/rna-ft-eval`、`/root/rna-ft-eval`、EFG/RARESeq/RNA-Sc 文件。
- 不停止、不抢占、不向其他项目 PID 发送信号。
- 新 bulk checkpoint 只写辅机根盘；共享盘仅写小文件 bridge。
- 主机磁盘低于 5 GB 时暂停同步，不删除既有 artifacts 或 HF cache。
