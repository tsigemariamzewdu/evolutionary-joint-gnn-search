# Phase 8 Status — Baseline Investigation

## Current status

Phase 8's reproduction **investigation** is complete. It did not produce a
GASSIP or EGNAS reproduction. Instead, it established which comparisons are
executable and scientifically matched under the deadline, recorded external
provenance and incompatibilities, and froze the comparator classification in
D-019. Full details are in `docs/BASELINE_REPRODUCTION_AUDIT.md`.

The first task was the lowest-risk missing comparison: an untuned standard
full-graph GCN on CiteSeer. The exact Phase 1 protocol ran with ten new seeds
after the Phase 7 confirmation had already frozen.

The reference completed 10/10 seeds and exactly 10 locked test evaluations with
no failures. It achieved test accuracy `0.7068 ± 0.0058` and Macro-F1
`0.6758 ± 0.0065`, with 59,366 parameters and 6.68 ms median inference latency.

Wide Phase 7 evolution achieved lower accuracy (`0.6885 ± 0.0162`) and Macro-F1
(`0.6571 ± 0.0173`) but retained only 70.9% of edges and used 69.3% of normalized
messages. It used substantially more parameters and was slower in measured
inference. The reference therefore narrows the positive Phase 7 result to
evolution versus matched random search; it is not a standard-GCN superiority
result.

## External audit outcome

- **GASSIP:** the KDD 2024 paper, CC BY 4.0 license, exact PDF checksum,
  reported protocol, and results were verified. No authoritative public
  implementation, source version, software license, or runnable configuration
  was located. It is classified unavailable for reproduction and may be used
  only as published, unmatched context.
- **EGNAS:** the official repository was pinned at commit
  `3a879036347e6d296ec678013f51816a18d850f3`. It has no repository license,
  pins PyTorch 1.13/CUDA 11.7, and its non-training import smoke failed because
  `torch_scatter` is absent from the validated CPU environment. More
  importantly, the released loop reads test accuracy every epoch, conflicting
  with the locked-test boundary, and EGNAS does not optimize input edges. It is
  classified as a partial setup audit, not a reproduction.
- **Approved direct comparators:** matched Pareto random search is the causal
  optimizer control; the locally executed full-graph GCN is contextual. External
  paper numbers must be placed in a separate table and cannot support controlled
  effect or runtime claims.

## Acceptance and remaining scientific gap

The phase acceptance criteria are satisfied by verified provenance or explicit
absence, honest reproduction classifications, a logged failed EGNAS smoke,
protocol/budget mapping, and the approved D-019 comparator rules. The external
methods themselves remain unreproduced, so controlled RQ2 evidence remains a
future-work gap. A later study needs author code or an explicitly labelled GASSIP
reimplementation, an isolated licensed EGNAS setup, removal of search-time test
access, and a predeclared matched protocol before any full run.
