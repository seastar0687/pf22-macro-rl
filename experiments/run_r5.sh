#!/usr/bin/env bash
# R5 (research plan, section 10): DQN and PPO on the 450 um chip, hint 1, seeds 0-2, two jobs at a time.
#   bash experiments/run_r5.sh            # run from anywhere
# Same settings as the 1000 um main runs (run_main.sh); writes experiments/results/main/<algo>_c450_h1_s<seed>/.
# Jobs whose run folder already has eval.json are skipped, so the script can be restarted.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=experiments/results/logs
mkdir -p "$LOGS"
PARALLEL=${PARALLEL:-2}

jobs() {
  for s in 0 1 2; do
    echo "dqn $s"
    echo "ppo $s"
  done
}

run_one() {
  algo=$1 seed=$2
  rid="${algo}_c450_h1_s${seed}"
  if [ -f "experiments/results/main/$rid/eval.json" ]; then
    echo "skip main/$rid (done)"
    return 0
  fi
  echo "$(date '+%F %T') start main/$rid"
  "$PY" "experiments/train_${algo}.py" --chip 450 --hint 1 --seed "$seed" --steps 500000 \
    --exp main --device mps --overwrite > "$LOGS/main_${rid}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') end   main/$rid exit=$rc"
}
export -f run_one
export PY LOGS

jobs | xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$@"' _
