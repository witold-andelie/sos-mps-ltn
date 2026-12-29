#!/usr/bin/env bash
# G6: converged multi-seed AML protocol (exact vs ST S=8 vs no-rule), 5 matched seeds.
# Order: cheap runs first (sampled, no-rule), then exact. One job at a time on the GPU.
# A finished run (its results JSON exists) is skipped, so the script can be restarted.
set -u
cd "$(dirname "$0")"
# On the author's machine torch needs a VC++ runtime preload: export PYTHONPATH=<repo>/work/pyfix
export PYTHONUNBUFFERED=1
run() {  # $1 = results file, rest = arguments
  local res=$1; shift
  if [ -f "$res" ]; then echo "skip $res"; return; fi
  echo "=== $(date '+%F %T') g6_train.py $*"
  py -3.13 -X utf8 g6_train.py "$@" > "run_$(basename "$res" .json).out" 2>&1
  echo "    exit $? at $(date '+%F %T')"
}
for s in 0 1 2 3 4; do run results_g6_sampled_S8_seed$s.json --mode sampled --S 8 --seed $s; done
for s in 0 1 2 3 4; do run results_g6_norule_seed$s.json --mode norule --seed $s; done
for s in 0 1 2 3 4; do run results_g6_exact_seed$s.json --mode exact --seed $s; done
py -3.13 -X utf8 g6_summary.py > summary.out 2>&1
echo "=== all done $(date '+%F %T')"
