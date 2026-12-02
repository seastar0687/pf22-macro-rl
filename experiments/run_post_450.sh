#!/usr/bin/env bash
# 450 um chip after R5 (run_r5.sh): baseline search, search on the 450-trained runs,
# zero-shot search of the 1000-trained hint-1 runs on 450, then SA / Tabu / GA from the starts.
#   bash experiments/run_post_450.sh        # waits until run_r5.sh has finished
# Finished steps (output file exists) are skipped, so the script can be restarted.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=experiments/results/logs
SEARCH=experiments/results/search
mkdir -p "$LOGS"
fail=0

while pgrep -f "experiments/run_r5.sh" > /dev/null; do
  sleep 60
done
echo "$(date '+%F %T') R5 finished"

step() {  # step <name> <done-file> <command...>
  name=$1 done_file=$2
  shift 2
  if [ -f "$done_file" ]; then
    echo "skip $name (done)"
    return 0
  fi
  echo "$(date '+%F %T') start $name"
  "$@" > "$LOGS/post_${name}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') end   $name exit=$rc"
  [ "$rc" -eq 0 ] || fail=1
}

step search_baseline_c450 "$SEARCH/baseline_c450/search.json" \
  "$PY" experiments/run_search.py --baseline --chip 450 --device mps

for algo in dqn ppo; do
  for s in 0 1 2; do
    run=experiments/results/main/${algo}_c450_h1_s$s
    if [ ! -f "$run/eval.json" ]; then
      echo "skip search_${algo}_c450_h1_s$s (training not finished)"
      fail=1
      continue
    fi
    step "search_${algo}_c450_h1_s$s" "$SEARCH/${algo}_c450_h1_s$s/search.json" \
      "$PY" experiments/run_search.py --run "$run" --device mps
    # zero-shot: the 1000-trained model of the same algorithm and seed, placed on 450
    step "search_${algo}_c1000_h1_s${s}_on_c450" "$SEARCH/${algo}_c1000_h1_s${s}_on_c450/search.json" \
      "$PY" experiments/run_search.py --run "experiments/results/main/${algo}_c1000_h1_s$s" --eval-chip 450 --device mps
  done
done

step sa_c450_h1_hard "experiments/results/sa_from_rl/c450_h1_hard/sa.json" \
  "$PY" experiments/run_sa_from_rl.py --chip 450 --hint 1 --rules hard

echo "$(date '+%F %T') all done fail=$fail"
exit "$fail"
