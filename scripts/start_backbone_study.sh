#!/bin/bash
# Waits for the main revision study, then runs. Resumes; prints no scores; no internet.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "scripts/revision_study.py --run" >/dev/null; do sleep 20; done
D=results/journal_revision/backbone_study; mkdir -p $D
sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))' nice -n 7 .venv/bin/python -W ignore scripts/backbone_study.py --run --workers "${1:-3}" >> $D/run.log 2>&1
echo "$(date +%H:%M) backbone study exit $?" >> $D/run.log
