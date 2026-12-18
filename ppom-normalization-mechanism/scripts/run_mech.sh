#!/bin/bash
# Usage:  bash run_mech.sh --smoke D E F G     (3 iterations, 1 run each, errors shown directly)
#         nohup bash run_mech.sh D > logs/mech_master.log 2>&1 &     (real runs; one or more of D E F G)
source /home/renku/work/opt/activate.sh
export PYTHONPATH=/home/renku/work/implementation-matters/src:/home/renku/work/implementation-matters/src/cox
cd /home/renku/work/implementation-matters/configs
SMOKE=0; if [ "$1" = "--smoke" ]; then SMOKE=1; shift; fi
mkdir -p logs
for e in "$@"; do
 if [ $SMOKE = 1 ]; then FILES=$(ls smoke_${e}_*.py); else FILES=$(ls mech_${e}_*.py); fi
 for f in $FILES; do
  echo "== $(date) start $f"
  rm -rf agent_configs agents
  python $f
  echo "   configs generated: $(ls agent_configs | wc -l)"
  if [ $SMOKE = 1 ]; then
    # run in this process (no worker pool) so any error is printed and stops the script
    python -c "import json, glob; from run import main; [main(json.load(open(c))) for c in sorted(glob.glob('agent_configs/*.json'))]" || { echo "!! SMOKE FAILED: $f"; exit 1; }
  else
    python ../run_agents.py agent_configs > logs/${f%.py}.log 2>&1
  fi
  echo "== $(date) done $f"
 done
done
echo "== ALL DONE"
