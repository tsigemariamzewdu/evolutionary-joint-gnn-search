#!/bin/bash
# Waits for the main revision study and the Roman-Empire file, then runs. Resumes; prints no scores; no internet.
# Start with an argument containing "revision_study.py --run" so the replication queue keeps its reduced share.
cd "$(dirname "$0")/.." || exit 1
S=~/assignments/external/heterophilous
while pgrep -f "scripts/revision_study.py --run" >/dev/null || pgrep -f run_official_ugs >/dev/null; do sleep 20; done
D=results/journal_revision/heterophilous_study; mkdir -p $D
run() { sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))' nice -n 5 .venv/bin/python -W ignore scripts/heterophilous_study.py --run --datasets "$1" --workers 6 >> $D/run.log 2>&1; echo "$(date +%H:%M) $1 exit $?" >> $D/run.log; }
run Chameleon
until [ "$(stat -f %z $S/roman_empire.npz)" = 20401489 ]; do sleep 30; done
run RomanEmpire
