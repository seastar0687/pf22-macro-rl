#!/usr/bin/env bash
# Pilots P2/P3 and main runs R1-R4 (research plan, section 10), two jobs at a time.
#   bash experiments/run_main.sh            # run from the project root
# Each job writes experiments/results/<exp>/<run_id>/ and a log in experiments/results/logs/.
# Jobs whose run folder already has eval.json are skipped, so the script can be restarted.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=experiments/results/logs
mkdir -p "$LOGS"
PARALLEL=${PARALLEL:-2}

jobs() {
  # priority order: pilots first (short), then R1/R2 interleaved, then R3/R4
  echo "dqn pilot_p3 1 100 200000"
  echo "ppo pilot_p2 1 100 200000"
  for s in 0 1 2; do
    echo "dqn main 1 $s 500000"
    echo "ppo main 1 $s 500000"
  done
  for s in 0 1 2; do
    echo "dqn main 0 $s 500000"
    echo "ppo main 0 $s 500000"
  done
}

run_one() {
  algo=$1 exp=$2 hint=$3 seed=$4 steps=$5
  rid="${algo}_c1000_h${hint}_s${seed}"
  if [ -f "experiments/results/$exp/$rid/eval.json" ]; then
    echo "skip $exp/$rid (done)"
    return 0
  fi
  echo "$(date '+%F %T') start $exp/$rid"
  "$PY" "experiments/train_${algo}.py" --chip 1000 --hint "$hint" --seed "$seed" --steps "$steps" \
    --exp "$exp" --device mps --overwrite > "$LOGS/${exp}_${rid}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') end   $exp/$rid exit=$rc"
}
export -f run_one
export PY LOGS

jobs | xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$@"' _
