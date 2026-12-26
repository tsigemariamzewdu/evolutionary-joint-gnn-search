#!/bin/bash
# Waits for the complete data file, then runs on the GPU with one worker. Resumes; prints no scores; no internet.
cd "$(dirname "$0")/.." || exit 1
until [ "$(stat -f %z ~/assignments/external/ogbn-arxiv/arxiv.zip)" = 83058288 ]; do sleep 20; done
D=results/journal_revision/arxiv_study; mkdir -p $D
sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))' .venv/bin/python -W ignore scripts/arxiv_study.py --run >> $D/run.log 2>&1
echo "$(date +%H:%M) arxiv exit $?" >> $D/run.log
