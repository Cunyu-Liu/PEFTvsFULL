#!/usr/bin/env bash
# RRA work-conserving multi-worker supervisor (amendment A1, 2026-12-09).
#
# Keeps RRA_WORKERS (default 3) rra_scheduler.py workers alive on this node.
# Concurrency safety is provided by the scheduler itself: per-RID flock,
# global admission flock with 5 s double recheck, fail-closed nvidia-smi
# sum-of-gates memory gate. All locks live on local disk (/root), where flock
# is atomic. Workers never signal other projects' processes; this supervisor
# only signals PIDs recorded in its own pidfiles AND verified via /proc
# cmdline to belong to this project. Stopping a worker does NOT kill running
# training cells (they live in their own sessions and close ledger/result).
#
# If any worker exits 3 (CUDA_UNAVAILABLE_ABORT), all workers are stopped and
# NOT restarted: evidence preserved, human inspection required.
#
# Usage: rra_supervisor_wc.sh {start|stop|status}
# Env: RRA_BASE_DIR, RRA_PYTHON, RRA_STATE_DIR, RRA_POLL_SECONDS, RRA_WORKERS,
#      RRA_MAX_CELLS
set -u

BASE="${RRA_BASE_DIR:-/home/cunyuliu/rna-resource-adaptation}"
PY="${RRA_PYTHON:-/home/cunyuliu/llr_env/bin/python}"
STATE="${RRA_STATE_DIR:-/root/rna_resource_adaptation/scheduler_state}"
POLL="${RRA_POLL_SECONDS:-30}"
WORKERS="${RRA_WORKERS:-3}"
MAX_CELLS="${RRA_MAX_CELLS:-808}"
SCHED="$BASE/scheduler/rra_scheduler.py"
LOG="$STATE/supervisor_wc.log"
PIDFILE="$STATE/supervisor_wc.pid"

mkdir -p "$STATE"
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"; }
pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
pid_matches() {
  local pid="$1" pattern="$2" cmd=''
  if [ -r "/proc/$pid/cmdline" ]; then
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)"
  else
    cmd="$(ps -p "$pid" -o command= 2>/dev/null)"
  fi
  case "$cmd" in *"$pattern"*) return 0 ;; *) return 1 ;; esac
}
read_pidfile() { [ -f "$1" ] && head -n1 "$1" | tr -d '[:space:]' || true; }

start() {
  exec 9> "$STATE/supervisor_wc.lock"
  if ! flock -n 9; then
    echo "another WC supervisor holds the lock; exiting"
    exit 0
  fi
  echo $$ > "$PIDFILE"
  trap 'log "supervisor TERM/INT; stopping workers"; stop_workers; rm -f "$PIDFILE"; exit 0' TERM INT
  log "WC supervisor started pid=$$ workers=$WORKERS poll=${POLL}s max_cells=$MAX_CELLS"
  declare -A WPID
  for i in $(seq 0 $((WORKERS - 1))); do
    "$PY" "$SCHED" worker --worker-id "$i" --poll-seconds "$POLL" --max-cells "$MAX_CELLS" \
      >> "$STATE/worker_${i}_stdout.log" 2>&1 &
    WPID[$i]=$!
    echo "${WPID[$i]}" > "$STATE/worker_${i}.pid"
    log "worker $i started pid=${WPID[$i]}"
  done
  local abort=0
  while true; do
    for i in $(seq 0 $((WORKERS - 1))); do
      local pid="${WPID[$i]:-}"
      if [ -z "$pid" ] || ! pid_alive "$pid"; then
        wait "$pid" 2>/dev/null
        local rc=$?
        rm -f "$STATE/worker_${i}.pid"
        if [ "$rc" -eq 3 ]; then
          log "worker $i CUDA_UNAVAILABLE_ABORT (rc=3); stopping ALL workers, evidence preserved"
          abort=1
          break
        fi
        if [ "$rc" -eq 0 ]; then
          log "worker $i exited cleanly (rc=0, max_cells); restarting"
        else
          log "worker $i exited rc=$rc; restart in 60s"
          sleep 60
        fi
        if [ -f "$SCHED" ]; then
          "$PY" "$SCHED" worker --worker-id "$i" --poll-seconds "$POLL" --max-cells "$MAX_CELLS" \
            >> "$STATE/worker_${i}_stdout.log" 2>&1 &
          WPID[$i]=$!
          echo "${WPID[$i]}" > "$STATE/worker_${i}.pid"
          log "worker $i restarted pid=${WPID[$i]}"
        fi
      fi
    done
    [ "$abort" -eq 1 ] && break
    sleep 10
  done
  stop_workers
  rm -f "$PIDFILE"
  log "WC supervisor stopped"
}

stop_workers() {
  for i in $(seq 0 $((WORKERS - 1))); do
    local wpid
    wpid="$(read_pidfile "$STATE/worker_${i}.pid")"
    if pid_alive "$wpid" && pid_matches "$wpid" "rra_scheduler.py"; then
      kill -TERM "$wpid" && log "stop: TERM worker $i pid=$wpid (training cells NOT killed)"
    fi
    rm -f "$STATE/worker_${i}.pid"
  done
}

stop() {
  local pid
  pid="$(read_pidfile "$PIDFILE")"
  if pid_alive "$pid" && pid_matches "$pid" "rra_supervisor_wc.sh"; then
    kill -TERM "$pid" && echo "sent TERM to WC supervisor pid=$pid"
  else
    echo "no live WC supervisor pidfile entry; stopping any recorded workers"
    stop_workers
  fi
}

status() {
  local pid
  pid="$(read_pidfile "$PIDFILE")"
  if pid_alive "$pid" && pid_matches "$pid" "rra_supervisor_wc.sh"; then
    echo "WC supervisor: running pid=$pid"
  else
    echo "WC supervisor: not running"
  fi
  for i in $(seq 0 $((WORKERS - 1))); do
    local wpid
    wpid="$(read_pidfile "$STATE/worker_${i}.pid")"
    if pid_alive "$wpid" && pid_matches "$wpid" "rra_scheduler.py"; then
      echo "worker $i: running pid=$wpid"
    else
      echo "worker $i: not running"
    fi
    if [ -f "$STATE/worker_${i}/progress.json" ]; then
      echo "--- worker $i last progress ---"
      cat "$STATE/worker_${i}/progress.json"
    fi
  done
  if command -v nvidia-smi > /dev/null 2>&1; then
    echo "--- gpu free (MiB) ---"
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || echo "nvidia-smi failed"
  fi
  [ -f "$LOG" ] && tail -n 8 "$LOG"
  return 0
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  *) echo "usage: $0 {start|stop|status}" >&2; exit 2 ;;
esac
