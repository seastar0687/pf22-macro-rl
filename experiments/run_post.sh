#!/usr/bin/env bash
# E3 search on every main run + the no-learning baseline, then E5 RL -> SA (hard, then soft rules).
#   bash experiments/run_post.sh            # run from anywhere; needs run_main.sh to have finished
# Search results go to experiments/results/search/, SA to experiments/results/sa_from_rl/.
# Finished steps (output file exists) are skipped, so the script can be restarted.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=experiments/results/logs
SEARCH=experiments/results/search
mkdir -p "$LOGS"
fail=0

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

step search_baseline_c1000 "$SEARCH/baseline_c1000/search.json" \
  "$PY" experiments/run_search.py --baseline --chip 1000 --device mps

for run in experiments/results/main/*_c1000_h*_s*; do
  rid=$(basename "$run")
  if [ ! -f "$run/eval.json" ]; then
    echo "skip search_$rid (training not finished)"
    fail=1
    continue
  fi
  step "search_$rid" "$SEARCH/$rid/search.json" "$PY" experiments/run_search.py --run "$run" --device mps
done

# hard = the formal comparison (same 10 um rule as the RL mask); soft = PF22 as published, for reference
for rules in hard soft; do
  for hint in 1 0; do
    step "sa_c1000_h${hint}_$rules" "experiments/results/sa_from_rl/c1000_h${hint}_$rules/sa.json" \
      "$PY" experiments/run_sa_from_rl.py --chip 1000 --hint "$hint" --rules "$rules"
  done
done

echo "$(date '+%F %T') all done fail=$fail"
exit "$fail"
