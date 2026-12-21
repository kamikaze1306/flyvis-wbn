#!/usr/bin/env bash
# Overnight training: real wiring (flow/9000/000) then shuffled wiring (flow/9001/000),
# both with the SAME number of iterations so the comparison is fair.
#
# Usage (Git Bash, from the repo root, venv active):
#     bash scripts/run_overnight.sh            # 4 h per run (8 h total)
#     bash scripts/run_overnight.sh 3.5        # 3.5 h per run
#     SEC_PER_ITER=0.41 bash scripts/run_overnight.sh   # skip the timing step
#
# Logs: results/train_real.log, results/train_shuffled.log
set -euo pipefail

HOURS_PER_RUN="${1:-4}"
SAFETY=0.7          # time_training.py ignores data loading + decoder -> keep 30% margin
mkdir -p results

SHUF="$(pwd -W 2>/dev/null || pwd)/results/shuffled_connectome_seed0.json"
if [ ! -f "$SHUF" ]; then
  echo "ERROR: $SHUF not found. Run the first code cell of notebook 04 first."; exit 1
fi

if [ -z "${SEC_PER_ITER:-}" ]; then
  echo ">> Measuring seconds per iteration (about 1-3 minutes)..."
  SEC_PER_ITER=$(python scripts/time_training.py --iters 20 | tee /dev/stderr \
                 | sed -n 's/.*median \([0-9.]*\) s \/ iteration.*/\1/p')
fi
if [ -z "$SEC_PER_ITER" ]; then echo "ERROR: could not read timing"; exit 1; fi

N=$(python -c "print(int($HOURS_PER_RUN*3600/$SEC_PER_ITER*$SAFETY)//1000*1000)")
END=$(python -c "import datetime as d; print((d.datetime.now()+d.timedelta(hours=2*$HOURS_PER_RUN)).strftime('%a %H:%M'))")
echo "=================================================================="
echo " seconds/iteration : $SEC_PER_ITER"
echo " iterations per run: $N   (same for both runs)"
echo " expected finish   : around $END"
echo "=================================================================="
if [ "$N" -lt 10000 ]; then
  echo "WARNING: fewer than 10,000 iterations; the models may barely learn. Consider more hours."
fi
echo "$N" > results/n_iters.txt

echo ">> [1/2] real wiring  -> flow/9000/000"
flyvis train-single ensemble_and_network_id=9000/000 task_name=flow \
    task.n_iters="$N" description=real_wiring_budget 2>&1 | tee results/train_real.log

echo ">> [2/2] shuffled wiring -> flow/9001/000"
flyvis train-single ensemble_and_network_id=9001/000 task_name=flow \
    task.n_iters="$N" description=shuffled_seed0 \
    network.connectome.file="$SHUF" 2>&1 | tee results/train_shuffled.log

echo ">> Done at $(date). Next: notebooks/05_compare_real_vs_shuffled.ipynb"
