#!/bin/bash
# Official UGS on PubMed, edge-list port. Rules: docs/UGS_SPARSE_PORT_PROTOCOL.md. Finished seeds are skipped.
cd "$(dirname "$0")/.." || exit 1
O=results/journal_revision/ugs_port; mkdir -p $O
one() { s=$1; f=$O/pubmed_seed$s.json; [ "$(grep -c '"round":' $f 2>/dev/null)" = 7 ] && exit 0
  t=$O/part_$s; mkdir $t 2>/dev/null || exit 0
  ~/assignments/external/ugs-venv/bin/python -W ignore scripts/run_ugs_sparse_port.py --official-root ~/assignments/external/ugs-official --dataset pubmed --seed $s --final-test --threads ${THREADS:-1} --output $t/r.json > $O/pubmed_seed$s.log 2>&1 && mv $t/r.json $f && rmdir $t; echo "$(date +%H:%M) pubmed seed $s exit $?" >> $O/run.log; }
export -f one; export O THREADS
printf '%s\n' ${@:-$(seq 5101 5115)} | xargs -P ${P:-3} -I{} bash -c 'one {}'
