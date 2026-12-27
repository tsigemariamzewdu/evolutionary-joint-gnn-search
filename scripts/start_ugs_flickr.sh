#!/bin/bash
# Official UGS on Flickr, edge-list port on the GPU, one run at a time. Rules: docs/UGS_SPARSE_PORT_PROTOCOL.md
cd "$(dirname "$0")/.." || exit 1
O=results/journal_revision/ugs_port; mkdir -p $O
for s in $(seq 5101 5115); do f=$O/flickr_seed$s.json; [ -e $f ] && continue
  t=$(mktemp -d $O/flickr_part.XXXX); ~/assignments/external/ugs-venv/bin/python -W ignore scripts/run_ugs_sparse_port_gpu.py --official-root ~/assignments/external/ugs-official --dataset flickr --seed $s --final-test --output $t/r.json > $O/flickr_seed$s.log 2>&1 || { echo "$(date +%H:%M) flickr seed $s FAILED" >> $O/run.log; exit 1; }
  mv $t/r.json $f; rmdir $t; echo "$(date +%H:%M) flickr seed $s exit 0" >> $O/run.log; done
