#!/bin/bash
# Overnight queue. Resumes: finished runs are skipped. Prints no scores.
cd "$(dirname "$0")/.." || exit 1
# No internet: a missing data file must stop the run, not start a download.
if [ -z "$NO_INTERNET" ]; then
    exec env NO_INTERNET=1 sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))' nice -n 5 "$PWD/scripts/start_revision_study.sh"
fi
D=results/journal_revision/revision_study; mkdir -p $D/official_ugs
( for n in cora citeseer; do for s in $(seq 5101 5115); do echo "$n $s"; done; done | xargs -P 3 -L 1 bash -c '
    o='$D'/official_ugs/$0_seed$1
    python3 -c "import json,sys; sys.exit(0 if len(json.load(open(\"$o.json\"))[\"rounds\"])==7 else 1)" 2>/dev/null && exit 0
    rm -f "$o.json"
    ~/assignments/external/ugs-venv/bin/python -W ignore scripts/run_official_ugs_cora.py --official-root ~/assignments/external/ugs-official --dataset $0 --seed $1 --rounds 7 --threads 2 --final-test --output "$o.json" > "$o.log" 2>&1
    echo "$(date +%H:%M) official UGS $0 $1 exit $?"' >> $D/ugs_queue.log 2>&1 ) &
.venv/bin/python -W ignore scripts/revision_study.py --run --workers 6 >> $D/run.log 2>&1
echo "$(date +%H:%M) study exit $?" >> $D/run.log
wait
