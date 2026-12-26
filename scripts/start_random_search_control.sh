#!/bin/bash
# Waits for the main revision study, then runs with 3 workers. Resumes; prints no scores; no internet.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "scripts/revision_study.py --run" >/dev/null; do sleep 20; done
D=results/journal_revision/random_search; mkdir -p $D
sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))' nice -n 5 .venv/bin/python -W ignore scripts/random_search_control.py --run --workers 3 >> $D/run.log 2>&1
echo "$(date +%H:%M) random search exit $?" >> $D/run.log
