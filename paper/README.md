# Final Paper Package

This directory contains the submission-oriented paper for the completed
cosine-backbone Pareto and ACO study.

## Files

- `Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf`:
  authoritative final submission paper, including the Group 16 member roster
  and contribution matrix on page 1.
- `FINAL_MANUSCRIPT.md`: editable manuscript source with its title and roster
  synchronized to the authoritative final PDF.
- `STATISTICAL_APPENDIX.md`: complete outcome summaries, paired Wilcoxon tests,
  effect sizes, and Win/Tie/Loss tables.
- `figures/joint_chromosome_repair.svg`: editable chromosome and
  cosine-forest-repair diagram.
- `figures/search_pipeline.svg`: editable leakage-controlled search pipeline.
- `figures/search_convergence.svg`: validation-only, 15-seed search discovery
  curves generated from saved search traces.
- `figures/strong_baseline_wtl.svg`: editable corrected Win/Tie/Loss results
  chart.
- `GROUP16_SUPPORTING_RESULTS_2026-12-20.zip`: compact archive containing all
  870 table-generating per-seed outcomes, analysis outputs, hashes, and frozen
  evaluation configurations.
- `SUBMISSION_CHECKLIST.md`: evidence checks and remaining author/upload tasks.

The strict numerical source of truth is
`results/phase2_revision_analysis/20261220T115912Z`. It validates all 22 search
cells (330 seed-level outcomes) and combines them with the 36 frozen
strong-baseline cells (540 outcomes), producing 870 locked outcomes in total.
Large result trees and transfer archives remain outside Git.

## Post-manuscript artifact update

The final PDF records the availability state at manuscript freeze, when the
compact supporting archive was still local and no release tag existed. For the
final course submission, the repository now publishes the two strict-analysis
files, the complete compact 870-outcome JSONL export, and the supporting ZIP.
The experiment implementation remains identifiable at commit `b1e39023...` and
tag `experiment-b1e3902`; the cleaned submission is tagged
`v1.0-submission`. This update changes artifact availability only, not any
experimental result or claim.

## Optional local preview renderings

The final PDF above is canonical. The following commands can create disposable
Word, HTML, and PDF previews for local review; these preview files are ignored
by Git so they cannot be confused with the submitted paper.

From the repository root:

```bash
env MPLCONFIGDIR=/tmp/group16-matplotlib \
  python3 scripts/generate_convergence_figure.py

pandoc paper/FINAL_MANUSCRIPT.md \
  --from=markdown+tex_math_dollars \
  --standalone \
  --resource-path=paper \
  --output=paper/FINAL_MANUSCRIPT.docx

pandoc paper/FINAL_MANUSCRIPT.md \
  --from=markdown+tex_math_dollars \
  --standalone \
  --resource-path=paper \
  --css=review.css \
  --output=paper/REVIEW_COPY.html

.venv/bin/weasyprint \
  paper/REVIEW_COPY.html \
  paper/REVIEW_COPY.pdf

pandoc paper/FINAL_MANUSCRIPT.md paper/STATISTICAL_APPENDIX.md \
  --from=markdown+tex_math_dollars \
  --standalone \
  --resource-path=paper \
  --css=review.css \
  --output=paper/GROUP16_FULL_PAPER.html

.venv/bin/weasyprint \
  paper/GROUP16_FULL_PAPER.html \
  paper/GROUP16_FULL_PAPER.pdf

python3 scripts/export_supporting_results.py \
  --analysis-root results/phase2_revision_analysis/20261220T115912Z
```

These commands do not replace the canonical final PDF.

## Evidence boundary

The proposed method records two significant wins, 19 ties, and 27 losses across
48 corrected comparisons. Both wins are against the evaluated local UGS
implementation at 70% retention: CiteSeer and Flickr. The Flickr UGS result has
zero variance across 15 seeds and is explicitly qualified in the manuscript.
The method does not significantly beat full GCN, GAT, GraphSAGE, random pruning,
or DropEdge. Connectivity repair creates no additional isolated nodes, but has
no significant accuracy advantage over unrepaired joint search. At 80% Flickr
sparsity, GA+ACO is numerically higher than GA but not significant
(`p=0.276855`). GASSIP and EGNAS remain published unmatched context.

Do not convert these results into universal SOTA, general GA superiority, or a
significant ACO-benefit claim.
