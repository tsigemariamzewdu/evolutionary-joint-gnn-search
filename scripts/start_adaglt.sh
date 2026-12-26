#!/bin/bash
# Official AdaGLT, Cora then CiteSeer, two runs at a time. Resumes; prints no scores; no internet.
cd "$(dirname "$0")/.." || exit 1
D=results/journal_revision/adaglt; mkdir -p $D; X=~/assignments/external
for d in cora citeseer; do for s in $(seq 5101 5115); do echo $d $s; done; done | xargs -P "${1:-2}" -L 1 bash -c '
  o='$D'/$0_seed$1.json; [ -s $o ] && exit 0
  PYTHONPATH=$PWD/.venv/lib/python3.14/site-packages sandbox-exec -p "(version 1)(allow default)(deny network-outbound (remote ip))" nice -n 6 '$X'/ugs-venv/bin/python -W ignore scripts/run_official_adaglt.py --official-root '$X'/adaglt-official --data '$X'/ugs-official/dataset --dataset $0 --seed $1 --output $o >> '$D'/run.log 2>&1
  echo "$(date +%H:%M) AdaGLT $0 $1 exit $?" >> '$D'/run.log'
