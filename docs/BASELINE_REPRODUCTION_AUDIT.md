# External Baseline Reproduction Audit

## Decision and classification

This audit was frozen on 2026-12-07 for the submission-deadline comparison.
Neither GASSIP nor EGNAS has been reproduced in this repository. The direct
experimental comparators remain the standard full-graph GCN and the matched
random-search control. GASSIP and EGNAS may appear only as clearly labelled
published context.

| Baseline | Relevance | Artifact status | Deadline classification |
|---|---|---|---|
| GASSIP | Differentiable joint graph sparsification, operation search, and network pruning | Paper verified; no authoritative public implementation located | Unavailable for reproduction; published context only |
| EGNAS | Evolutionary architecture and hyperparameter search; it does not optimize the input graph | Official repository and exact commit verified; import smoke fails in the project environment | Partial setup audit, not a reproduction; published context only |
| Full-graph GCN | Fixed non-search neural baseline | Implemented under the repository's locked protocol | Direct contextual comparator |
| Pareto random search | Same joint representation, objectives, constraints, fidelity, and candidate budget as evolution | Implemented and repeatedly evaluated | Primary matched search-strategy comparator |

This classification resolves D-106 for the current deadline. It does not claim
that a future isolated GPU reproduction is impossible.

## GASSIP provenance and feasibility

- Paper: Beini Xie et al., *Towards Lightweight Graph Neural Network Search with
  Curriculum Graph Sparsification*, KDD 2024,
  <https://doi.org/10.1145/3637528.3671706>.
- Reviewed author-hosted PDF:
  <https://mn.cs.tsinghua.edu.cn/xinwang/PDF/papers/2024_Towards%20Lightweight%20Graph%20Neural%20Network%20Search%20with%20Curriculum%20Graph%20Sparsification.pdf>.
- Exact reviewed PDF SHA-256:
  `f17765bdb07f929674c89dfcc9bc85338afba5ea12dac59869dfb45af0909357`.
- Paper license: Creative Commons Attribution 4.0.
- Code provenance: the paper contains no code or GitHub link, and targeted title,
  author, acronym, and GitHub searches on 2026-12-07 did not locate an
  authoritative implementation. There is therefore no repository version,
  software license, executable configuration, or source checksum to verify.

The paper describes a two-layer supernet for Cora, CiteSeer, and PubMed with
GCNConv, GATConv, SAGEConv, ArmaConv, and Linear operations. It fixes supernet
training at 250 epochs, warm-up at 10 epochs, and sampled architectures at
`K=2`; reported architecture evaluation retrains use 100 runs. This differs
materially from our independent-candidate, no-weight-sharing, 60-candidate
protocol. Reimplementing the paper from prose before the deadline would be a new
implementation, not a verified reproduction.

Published GASSIP test accuracies are `83.20 +/- 0.42` on Cora,
`71.41 +/- 0.57` on CiteSeer, and `79.50 +/- 0.30` on PubMed. The paper says
these are means and standard deviations over 100 runs. These values are retained
as literature context only: the search space, training scheme, graph-mask
mechanism, selection process, budgets, and statistical units are not matched to
ours.

## EGNAS provenance and compatibility smoke

- Paper: Younkyung Jwa, Chang Wook Ahn, and Man-Je Kim, *EGNAS: Efficient
  Graph Neural Architecture Search Through Evolutionary Algorithm*, Mathematics
  12(23):3828, 2024, <https://doi.org/10.3390/math12233828>.
- Official repository: <https://github.com/JwaYounkyung/EGNAS>.
- Audited commit: `3a879036347e6d296ec678013f51816a18d850f3`, dated
  2024-11-30.
- Repository license: no `LICENSE` or `COPYING` file was present at the audited
  commit. The paper is CC BY 4.0, but that does not establish a software license
  for the repository.
- Audited README SHA-256:
  `6dd2877b0fdd2a79b2a55492ddbd782951d99e5c3d5f8fd903af813a78c35783`.

The README pins Python 3.10, PyTorch 1.13.0, CUDA 11.7, separate PyG extension
wheels, TorchSnooper, and hyperopt. The current experiment environment is Python
3.10.12, PyTorch 2.6.0 CPU, PyG 2.8.1, with no available CUDA device. A
non-training CLI/import smoke failed before argument parsing with
`ModuleNotFoundError: No module named 'torch_scatter'`. Installing the legacy
CUDA stack into the validated project environment would risk breaking the
completed experiments, while an isolated environment plus a suitable GPU could
not be validated within the deadline.

There is also a protocol conflict independent of dependencies. The released
`gnn_model_manager.py` computes test accuracy every training epoch and retains a
test value at the validation-selected epoch. Our protocol permits no test access
during training or search and exactly one locked test evaluation per final
retrain. Altering this loop would create a local reimplementation rather than an
unchanged reproduction.

EGNAS searches architecture and training hyperparameters on the original graph;
it is therefore an evolutionary architecture-search comparator, not a joint
input-graph/architecture comparator. Its released scripts use population 20,
50 generations, 200 epochs with inherited parameter sharing and half epochs,
and the public Planetoid split. The paper reports results from the five best
validation models without final retraining, another material difference from
our from-scratch final evaluation.

Published EGNAS-10 test accuracies are `83.80` on Cora, `73.90` on CiteSeer,
and `79.50` on PubMed; the table reports zero standard deviation for these
entries. Published search times are 9.1, 17.2, and 44.4 minutes respectively,
measured on RTX 2080/Xeon hardware for Cora and CiteSeer and TITAN V/Threadripper
hardware for PubMed. They are not normalized comparisons with this CPU-only
study.

## Protocol mapping

| Dimension | This repository | GASSIP publication | EGNAS release/publication |
|---|---|---|---|
| Optimized input graph | Yes, discrete undirected edge mask | Yes, differentiable graph mask | No |
| Optimized neural architecture | Yes, evolutionary | Yes, differentiable operation mask | Yes, evolutionary |
| Resource enters search | Retained edges and normalized messages are Pareto objectives | Graph, operation, and weight sparsification | No matched graph-resource objective |
| Candidate training | Independent weights, at most 80 epochs | Weight-sharing supernet, 250 epochs | Inherited parameter sharing, 100/200 epochs |
| Search budget | 60 candidates per method/constraint/seed | Not expressible as matched independent candidates | Approximately 1,000 candidate-model evaluations in the paper |
| Final evaluation | Frozen compromise, three from-scratch retrains | Reported 100-run evaluation | Top five validation models without retraining |
| Test boundary | Zero search access; once per final retrain | Insufficient released code to verify | Released code reads test accuracy every epoch |
| Executable here | Yes, CPU | No public verified implementation | No; import smoke failed and pinned stack is CUDA-era |

## What may and may not be claimed

Allowed:

- compare evolution directly with matched random search under identical local
  representation, objectives, constraints, fidelity, and candidate counts;
- use the locked full-graph GCN as a directly executed contextual reference; and
- show GASSIP/EGNAS paper numbers in a separate `published, unmatched` table with
  an explicit protocol warning.

Not allowed:

- call GASSIP or EGNAS reproduced, rerun, or directly beaten;
- subtract their published accuracy or runtime from ours as a controlled effect;
- compare cross-paper search minutes as optimizer efficiency; or
- imply that EGNAS performs joint input-graph and architecture optimization.

## Fastest defensible follow-up

After submission, the shortest credible external comparison is not to retrofit
paper numbers. It is to obtain the authors' GASSIP implementation or write an
explicitly labelled reimplementation, then create an isolated EGNAS legacy
environment, remove all search-time test access before any new dataset is
inspected, and predeclare a matched dataset/split, candidate or compute budget,
search space, final-retraining rule, and seed count. Until then, local random
search is the causal optimizer control and the external methods are literature
context.
