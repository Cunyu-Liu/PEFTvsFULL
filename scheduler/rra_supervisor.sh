#!/usr/bin/env bash
# RRA single-node scheduler supervisor (independent project, secondary server).
#
# Keeps exactly one rra_scheduler.py worker alive (flock singleton), restarts
# it 60 s after a crash, and STOPS without restarting when the worker exits 3
# (CUDA_UNAVAILABLE_ABORT: preserve evidence, human inspection required).
# Signals are only ever sent to PIDs recorded in our own pidfiles AND verified
# against /proc cmdline (or ps) to belong to this project; other projects'
# processes are never touched. Stopping the supervisor/worker does not kill a
# running training cell: the cell finishes in its own session and closes its
# ledger/result, and the next worker start skips it via result+run_id+CONVERGED.
#
# Usage: rra_supervisor.sh {start|stop|status|foreground}
# Env overrides: RRA_BASE_DIR, RRA_PYTHON, RRA_STATE_DIR, RRA_POLL_SECONDS.
set -u

BASE="${RRA_BASE_DIR:-/home/cunyuliu/rna-resource-adaptation}"
PY="${RRA_PYTHON:-/home/cunyuliu/llr_env/bin/python}"
STATE="${RRA_STATE_DIR:-/root/rna_resource_adaptation/scheduler_state}"
POLL="${RRA_POLL_SECONDS:-300}"
SCHED="$BASE/scheduler/rra_scheduler.py"
LOG="$STATE/supervisor.log"
PIDFILE="$STATE/supervisor.pid"
WORKER_PIDFILE="$STATE/worker.pid"

mkdir -p "$STATE"

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"; }

pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }

# Verify a PID's command line belongs to this project before any signal.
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

foreground() {
  exec 9> "$STATE/supervisor.lock"
  if ! flock -n 9; then
    log "another supervisor holds $STATE/supervisor.lock; exiting"
    exit 0
  fi
  echo $$ > "$PIDFILE"
  trap 'log "supervisor received TERM/INT; stopping"; rm -f "$PIDFILE"; exit 0' TERM INT
  log "supervisor started pid=$$ poll=${POLL}s sched=$SCHED"
  while true; do
    if [ ! -f "$SCHED" ]; then
      log "scheduler missing at $SCHED; retry in 60s"
      sleep 60 & wait $!
      continue
    fi
    "$PY" "$SCHED" worker --worker-id 0 --poll-seconds "$POLL" \
      >> "$STATE/worker_stdout.log" 2>&1 &
    worker_pid=$!
    echo "$worker_pid" > "$WORKER_PIDFILE"
    wait "$worker_pid"
    rc=$?
    rm -f "$WORKER_PIDFILE"
    case "$rc" in
      0)
        log "worker exited cleanly (rc=0); supervisor stopping"
        break
        ;;
      3)
        log "worker CUDA_UNAVAILABLE_ABORT (rc=3); NOT restarting, evidence preserved in $STATE"
        break
        ;;
      143|130)
        log "worker terminated by signal (rc=$rc); supervisor stopping"
        break
        ;;
      *)
        log "worker exited rc=$rc; restarting in 60s"
        sleep 60 & wait $!
        ;;
    esac
  done
  rm -f "$PIDFILE"
}

start() {
  local pid
  pid="$(read_pidfile "$PIDFILE")"
  if pid_alive "$pid" && pid_matches "$pid" "rra_supervisor.sh"; then
    echo "supervisor already running pid=$pid"
    return 0
  fi
  nohup bash "$0" foreground >> "$LOG" 2>&1 &
  echo "supervisor launching (nohup pid=$!); log: $LOG"
}

stop() {
  local pid wpid
  pid="$(read_pidfile "$PIDFILE")"
  if pid_alive "$pid" && pid_matches "$pid" "rra_supervisor.sh"; then
    kill -TERM "$pid" && log "stop: TERM supervisor pid=$pid"
    echo "sent TERM to supervisor pid=$pid"
  else
    echo "no live supervisor pidfile entry"
  fi
  wpid="$(read_pidfile "$WORKER_PIDFILE")"
  if pid_alive "$wpid" && pid_matches "$wpid" "rra_scheduler.py"; then
    kill -TERM "$wpid" && log "stop: TERM worker pid=$wpid"
    echo "sent TERM to worker pid=$wpid (running training cells are NOT killed)"
  else
    echo "no live worker pidfile entry"
  fi
}

status() {
  local pid wpid
  pid="$(read_pidfile "$PIDFILE")"
  wpid="$(read_pidfile "$WORKER_PIDFILE")"
  if pid_alive "$pid" && pid_matches "$pid" "rra_supervisor.sh"; then
    echo "supervisor: running pid=$pid"
  else
    echo "supervisor: not running"
  fi
  if pid_alive "$wpid" && pid_matches "$wpid" "rra_scheduler.py"; then
    echo "worker: running pid=$wpid"
  else
    echo "worker: not running"
  fi
  if [ -f "$STATE/worker_0/progress.json" ]; then
    echo "--- last progress ---"
    cat "$STATE/worker_0/progress.json"
  fi
  if command -v nvidia-smi > /dev/null 2>&1; then
    echo "--- gpu free (MiB) ---"
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || echo "nvidia-smi failed"
  fi
  echo "--- supervisor log tail ---"
  if [ -f "$LOG" ]; then tail -n 5 "$LOG"; fi
  return 0
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  foreground) foreground ;;
  *) echo "usage: $0 {start|stop|status|foreground}" >&2; exit 2 ;;
esac