# PubMed Deadline-Scoped Feasibility Results

## Evidence status

PubMed is a completed third-dataset feasibility transfer, not a repeated
confirmation. The fixed GCN reference used ten model seeds. The frozen Phase 7
search used one outer seed, so evolution-versus-random differences are
descriptive and do not have a search-seed uncertainty interval or significance
claim. Standard deviations over the three final retrains measure only model
initialization variability conditional on one selected compromise.

The dataset contract, settings, seeds, and budgets were frozen in D-018 before
any PubMed predictive or test metric was observed.

## Dataset and information boundary

- Source: PyG Planetoid PubMed, public split, row-normalized features.
- Nodes/features/classes: 19,717 / 500 / 3.
- Stored directed entries / canonical undirected edges: 88,648 / 44,324.
- Split: 60 train, 500 validation, 1,000 locked test, 18,157 unassigned.
- Original isolated nodes: zero; the topology-aware repair permits no new
  isolated nodes.
- Search and fidelity evaluation use training and validation information only.
  Each frozen final retrain may evaluate the locked test set exactly once.
- All eight raw Planetoid file checksums are embedded in the loader and verified
  before execution.

## Full-graph GCN context

The unchanged Phase 1 GCN completed seeds 2401–2410. Each seed trained for 200
epochs with validation-loss checkpoint selection and made exactly one final test
evaluation.

| Metric | Mean +/- sample SD |
|---|---:|
| Test accuracy | 0.7915 +/- 0.0044 |
| Test Macro-F1 | 0.7883 +/- 0.0034 |
| Validation accuracy | 0.7966 +/- 0.0049 |
| Selected best epoch | 193.7 +/- 5.2 |
| Median inference latency | 11.34 +/- 0.39 ms |

The model has 8,067 trainable parameters and uses the full graph. The ten runs
consumed 71.08 summed training seconds and 78.82 seconds external wall time on
CPU, with 480,180 KiB peak RSS.

Artifact:
`results/baseline_confirmation/pubmed_gcn_contextual_baseline_20261207T084935Z`.

## Frozen search transfer

The search uses exactly the Phase 7 algorithm and objectives:

1. validation cross-entropy;
2. retained canonical-edge ratio; and
3. directed-message count normalized by the full-graph GCN.

Evolution and random search each receive 60 unique candidates under the high
70–95% and wide 50–95% retention constraints. Candidate models train for at
most 80 epochs. The separate fidelity diagnostic compares 30 and 120 epochs on
12 candidates. Four compromises are frozen before three from-scratch final
retraining seeds each.

The smoke run completed 32/32 candidate evaluations and eight fidelity fits in
388.00 seconds with zero failures, zero test evaluations, zero new isolates, and
all retention bounds satisfied. The calibrated full-run estimate was 2.5–4 CPU
hours, 1–1.5 GiB peak RAM, and 0.4–0.6 GiB ignored artifacts.

The full run completed 240/240 search candidates, 24/24 fidelity fits, and 12/12
final retrains with zero candidate failures and zero search/fidelity test
accesses. Every candidate was unique within its run, every graph stayed inside
its frozen integer-rounded retention bounds, and no graph created an isolated
node. At the 95% endpoint, half-up rounding retains 42,108/44,324 edges
(`0.9500045`), the nearest feasible discrete count.

### Search-stage outcome

| Constraint/method | Hypervolume | Front size | Selected validation loss | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| High evolution | 3.5912 | 6 | 0.5720 | 0.8025 | 0.6565 | 32,227 |
| High random | 4.0356 | 8 | 0.5909 | 0.7941 | 0.7406 | 32,137 |
| Wide evolution | 6.1931 | 7 | 0.6043 | 0.6681 | 0.6375 | 32,131 |
| Wide random | 6.4846 | 9 | 0.5921 | 0.6343 | 0.8693 | 16,595 |

Random search has higher primary Pareto hypervolume in both constraints. High
evolution selects lower validation loss and message cost but retains 0.84
percentage points more edges. Wide evolution selects lower message cost, but
random has lower validation loss, retains 3.38 percentage points fewer edges,
and uses about half the parameters. The search-stage primary result therefore
does not favor evolution.

### Fidelity diagnostic

The 30-versus-120-epoch validation-loss rankings have Spearman rho `0.3287`
with descriptive `p=0.2969`; top-quartile overlap is 1/3. Candidate ranking at
30 epochs transfers poorly on PubMed. This was diagnostic only and did not
change the frozen 80-epoch search or its selected compromises.

### Locked final outcome

Each entry below is mean +/- sample SD across final seeds 2601–2603, conditional
on the single outer search seed 2501.

| Constraint/method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters | Inference ms |
|---|---:|---:|---:|---:|---:|---:|
| High evolution | 0.7733 +/- 0.0006 | 0.7673 +/- 0.0006 | 0.8025 | 0.6565 | 32,227 | 131.73 +/- 5.74 |
| High random | 0.7660 +/- 0.0035 | 0.7592 +/- 0.0049 | 0.7941 | 0.7406 | 32,137 | 133.51 +/- 4.86 |
| Wide evolution | 0.7677 +/- 0.0031 | 0.7631 +/- 0.0025 | 0.6681 | 0.6375 | 32,131 | 127.40 +/- 10.66 |
| Wide random | 0.7513 +/- 0.0067 | 0.7457 +/- 0.0078 | 0.6343 | 0.8693 | 16,595 | 128.37 +/- 1.02 |

Using the same final initialization seeds, evolution is higher on all three
retraining pairs in both constraints. High evolution minus random is `+0.0073`
accuracy, `+0.0080` Macro-F1, and `-0.0841` normalized messages, while retaining
`+0.0084` more edges. Wide evolution minus random is `+0.0163` accuracy,
`+0.0174` Macro-F1, and `-0.2318` normalized messages, while retaining `+0.0338`
more edges and using 15,536 more parameters.

This is a positive **conditional final-model feasibility signal** for evolution
relative to matched random search. It is not a demonstrated search-level
advantage because the primary hypervolume goes in the opposite direction, the
low-fidelity ranking is weak, and only one outer search seed was run. The three
final retrains cannot substitute for independent search seeds.

### Standard-GCN boundary

| Method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters | Inference ms |
|---|---:|---:|---:|---:|---:|---:|
| Full-graph GCN | 0.7915 +/- 0.0044 | 0.7883 +/- 0.0034 | 1.0000 | 1.0000 | 8,067 | 11.34 +/- 0.39 |
| High evolution | 0.7733 +/- 0.0006 | 0.7673 +/- 0.0006 | 0.8025 | 0.6565 | 32,227 | 131.73 +/- 5.74 |
| Wide evolution | 0.7677 +/- 0.0031 | 0.7631 +/- 0.0025 | 0.6681 | 0.6375 | 32,131 | 127.40 +/- 10.66 |

The standard GCN is 1.82 accuracy points above high evolution and 2.38 points
above wide evolution, while using about one quarter of the parameters and much
lower measured latency. Evolution reduces input edges by about 20–33% and the
message proxy by about 34–36%. Because the GCN has ten model seeds but evolution
has one selected outer search seed with three conditional retrains, these are
descriptive differences, not a fabricated paired or independent significance
test. Evolution does not establish superiority over the standard GCN.

## Cost and audit

- Search: 11,258 actual candidate epochs and 2,275.67 summed training seconds;
  per-run wall times sum to 3,518.50 seconds.
- Fidelity: 1,800 epochs and 331.48 summed training seconds.
- Final retraining: 1,682 epochs and 468.44 summed training seconds.
- End-to-end recorded experiment time: 4,392.87 seconds (1 h 13 m); external
  process wall time was 1 h 17 m 37 s.
- Peak RSS: 1,084,836 KiB (about 1.03 GiB); CPU only.
- Artifact: 21 files, approximately 349 MiB, under
  `results/resource_aware_feasibility/pubmed_resource_aware_feasibility_20261207T085122Z`.
- Source config SHA-256:
  `bfba00c77fcdd18a548b0086240913ea24837a7b16eb1efe5c7b1ddd46061355`.
- Resolved config SHA-256:
  `e55a836428b2aa7c99c9080ddb05ed18dab265e051b39b03fbb672f161f0ffbd`.
- Pre-test selection SHA-256:
  `2c4df3c5e2da3d0ec228b3b8bf52780eaf4ba1a4e73cb4b8440eddc1b0b6e9f1`.
- Manifest SHA-256:
  `764761822e2e394646dbf5a2768865104efcd66c1d456e355dc7a2a3e54d6442`.
- Artifact-set SHA-256 excluding `.run.lock`:
  `f2682712c00694578f1d284bdc36ba61a4c00ff09c2a302c85e95ef069d2d200`.

## External published context

GASSIP reports PubMed accuracy `79.50 +/- 0.30` over its stated 100-run
evaluation. EGNAS-10 reports PubMed accuracy `79.50` with a tabled standard
deviation of zero. Our GCN mean is numerically `79.15%`, high evolution is
`77.33%`, and wide evolution is `76.77%`, but these values are not a controlled
ranking: the external search spaces, weight-sharing schemes, candidate budgets,
selection/final-evaluation rules, resource objectives, and hardware differ.
Neither external method was reproduced here. See
`docs/BASELINE_REPRODUCTION_AUDIT.md` before using this context in a manuscript.

## Defensible conclusion

PubMed gives a useful positive extension: conditional on one unchanged outer
search, evolution's frozen compromises outperform matched random compromises on
all three final initialization seeds and use fewer normalized messages. Together
with the repeated CiteSeer wide-condition result, this supports further study of
the predictive/message trade-off. PubMed does not independently confirm it:
random search has better Pareto hypervolume, the GCN is predictively stronger and
far simpler, candidate-fidelity agreement is weak, and search-seed uncertainty is
unknown. A publishable confirmatory extension needs at least five predeclared
PubMed outer seeds, preferably ten, without changing this protocol.
