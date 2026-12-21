# Submission Checklist

## Completed evidence and writing checks

- [x] Full paper includes abstract, introduction, related work, proposed
  solution, experiments, discussion, conclusion, references, and reproduction
  commands.
- [x] Cosine-similarity maximum spanning forest is formally defined, with a
  proof that every original nontrivial component is preserved and no new
  isolated node is introduced.
- [x] CiteSeer's 48 input isolates and the distinction between an MST and a
  maximum spanning forest are stated explicitly.
- [x] Prescribed analytical MAC objective
  `L * (|V| * d_h^2 + |E'| * d_h)` is used in two-objective NSGA-II selection;
  its abstraction limits are disclosed and operator-specific message MACs
  remain a separate audit metric.
- [x] The operator-aware audit MAC convention specifies directed-edge
  duplication, self-loops, per-operator aggregation, GAT-head exclusions, and
  excluded dense transformations exactly as implemented.
- [x] Protocol and audit MAC means and sample SDs are reported for every
  searched condition; deterministic fixed-architecture cells are identified by
  zero cost SD.
- [x] Vector chromosome/repair and leakage-controlled pipeline diagrams are
  included, with formal Big-O time, search-overhead memory, and candidate-GNN
  training-memory complexity.
- [x] Validation-only convergence/discovery curves are reported from saved
  traces over 15 seeds and explicitly distinguished from test curves and proof
  of global convergence.
- [x] Full GCN, GAT, and GraphSAGE, random pruning, DropEdge, and UGS are
  compared across Cora, CiteSeer, PubMed, and Flickr.
- [x] Accuracy, edge retention, protocol MACs, audit message MACs, normalized
  Dirichlet energy, and isolated-node counts are reported.
- [x] All proposed-method conditions use 15 paired seeds; 22/22 cells and
  330/330 outcomes pass strict validation.
- [x] Analysis combines these outcomes with 540 frozen baseline
  outcomes, for 870 locked outcomes total.
- [x] Two-sided paired Wilcoxon/Pratt tests, Holm correction, rank-biserial
  effects, and complete Win/Tie/Loss tables are reported.
- [x] Four component conditions are reported on all four datasets with adjusted
  p-values.
- [x] Optional ACO hybridization is implemented and tested against matched GA at
  Flickr's feasible 80% sparsity boundary.
- [x] Negative and inconclusive evidence is retained: overall W/T/L is 2/19/27,
  repair has no significant accuracy benefit over no repair, and ACO is a tie.
- [x] GASSIP and EGNAS are labelled published/unmatched rather than reproduced.
- [x] The zero-variance Flickr UGS outcome and its local-implementation claim
  boundary are disclosed.
- [x] Mathematical infeasibility of 90% sparsity under the protected-forest
  guarantee is reported instead of silently weakening the guarantee.
- [x] The GitHub URL returned HTTP 200 without authentication on 20 December
  2026, and the public-artifact boundary is stated.
- [x] `GROUP16_SUPPORTING_RESULTS_2026-12-20.zip` contains the complete 870-row
  compact per-seed evidence, final analysis, configurations, hashes, and export
  instructions.
- [x] The canonical final PDF is
  `Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf`; page
  1 contains the Group 16 roster and contribution matrix. Its SHA-256 is
  `8f9a7a307b38fddaa98b9a29e06e147f489c118da9fbb991409b2eafeea4a892`.
- [x] Full repository tests pass (104/104); strict reanalysis reproduces the
  frozen `tables.md` byte-for-byte and differs in `analysis.json` only by its
  generation timestamp. Final `git diff --check` is clean.

## Author actions required before upload

- [x] Confirm the exact title and author order.
- [x] Confirm the Addis Ababa University school affiliation.
- [ ] Confirm the corresponding-author email.
- [x] Add the group-approved full-paper contribution matrix.
- [x] Include student IDs and the contribution matrix on page 1 and in the
  repository README.
- [ ] Apply any required shared paper template, page limit, and citation style.
- [ ] Inspect every page, equation, figure, and table in the final PDF at 100%.
- [ ] Push the final source revision and confirm that the GitHub main branch
  contains the exact submitted version.
- [ ] Upload the final manuscript PDF and public repository link cleanly to the
  shared course folder before the deadline.
- [ ] Upload `GROUP16_SUPPORTING_RESULTS_2026-12-20.zip` with the paper package
  to the shared course folder.
- [ ] Keep a local copy of the exact uploaded PDF and its checksum.

## Claims that must remain unchanged without a new experiment

- Significant proposed-method wins are limited to UGS on CiteSeer and Flickr at
  70% retention; the full comparison is 2 wins, 19 ties, and 27 losses.
- No significant win is observed against full GCN, GAT, GraphSAGE, random
  pruning, or DropEdge.
- Repair preserves original components and prevents new isolates, but it does
  not significantly improve accuracy over unrepaired joint search.
- GA+ACO is numerically higher than GA at 80% Flickr sparsity, but the paired
  result is nonsignificant (`p=0.276855`).
- MAC and Dirichlet-energy differences do not prove wall-time, energy,
  robustness, or causality.
- GASSIP and EGNAS were not reproduced under the local protocol.
