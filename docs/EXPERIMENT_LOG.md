# Experiment Log

## Rules

- This file currently contains templates only; no experiment has been run during initialization.
- **2026-12-05 correction:** the preceding sentence describes the initialization
  state only. Phase 1 smoke checks and the five-seed baseline have now run; the
  reportable baseline and locked evaluation are recorded below.
- Append one entry per attempted run or clearly identified batch, including failed and stopped runs.
- Never edit away an inconvenient outcome. If a correction is required, retain the original statement and add a dated correction.
- Store bulky machine-readable metrics and traces outside Git by default, but record their relative path, schema/version, checksum, and archival location here.
- An experiment ID must map to a frozen configuration, code revision, dataset/split, seeds, environment, and decision-log state.
- Never include test metrics in search entries. Add locked test results only in a distinct final-evaluation entry after selection is complete.

## Experiment index

| Experiment ID | Date | Phase | RQ | Method/condition | Status | Config | Code revision | Result artifact | Summary |
|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | No experiments run | Not started | — | — | — | Initialization only |
| EXP-20261205-001 | 2026-12-05 | 1 | Foundation | Cora GCN, five predeclared CPU seeds | Completed | `configs/baseline/cora_gcn.yaml` | `d623f451` + recorded dirty state | `results/baseline/cora_gcn_public_split_20261205T134705Z` | Validation accuracy 0.7916 ± 0.0043; training wall time 13.85 s total |
| TEST-20261205-001 | 2026-12-05 | 1 | Foundation | Locked Cora test evaluation | Completed | Resolved config SHA-256 `073100e5...` | Same as EXP-20261205-001 | Same artifact | Test accuracy 0.8132 ± 0.0061; macro-F1 0.8019 ± 0.0065 |
| EXP-20261205-002 | 2026-12-05 | 2 | RQ1 reference | Random/cosine/Jaccard retention grid | Completed | `configs/sparsification/cora_reference.yaml` | `d70080e` + recorded Phase 2 dirty state | `results/sparsification/cora_reference_sparsification_20261205T142319Z` | 36 graph conditions; 180 model fits; 456.24 s |
| TEST-20261205-002 | 2026-12-05 | 2 | RQ1 reference | Locked sparsification-grid evaluation | Completed | Resolved config SHA-256 `2436cf93...` | Same as EXP-20261205-002 | Same artifact | Best observed sparse test accuracy: random 90%, 0.8020 ± 0.0053 |
| EXP-20261206-001 | 2026-12-06 | 3 | Search foundation | Exhaustive architecture-space validation | Completed | `configs/architecture/cora_space_validation.yaml` | `d70080e` + recorded Phase 2/3 dirty state | `results/architecture_validation/cora_architecture_space_validation_20261206T074616Z` | 2,025/2,025 forward/backward checks passed |
| EXP-20261206-002 | 2026-12-06 | 4 | RQ1 architecture ablation | Evolution vs random architecture search | Completed | `configs/search/cora_architecture_search.yaml` | `d70080e` + recorded Phase 2–4 dirty state | `results/architecture_search/cora_architecture_search_20261206T084656Z` | 240/240 candidates; zero failures; no test access |
| TEST-20261206-001 | 2026-12-06 | 4 | RQ1 architecture ablation | Locked selected-architecture evaluation | Completed | Pre-test SHA-256 `3fda50cc...` | Same as EXP-20261206-002 | Same artifact | Evolution 0.7966 ± 0.0155 vs random 0.7997 ± 0.0102 accuracy |
| EXP-20261206-003 | 2026-12-06 | 5 | Search foundation | Four-way graph-search smoke check | Completed | `configs/search/cora_graph_search.yaml` | `0547355` + Phase 5 dirty state | `results/graph_search/cora_graph_representation_search_smoke_20261206T093315Z` | 32/32 candidates; zero failures; zero test evaluations |
| EXP-20261206-004 | 2026-12-06 | 5 | RQ1 graph ablation | Direct/compact evolution vs random | Completed | `configs/search/cora_graph_search.yaml` | `0547355` + recorded Phase 5 dirty state | `results/graph_search/cora_graph_representation_search_20261206T093046Z` | 480/480 candidates; zero failures; no test access |
| TEST-20261206-002 | 2026-12-06 | 5 | RQ1 graph ablation | Locked selected-graph evaluation | Completed | Pre-test SHA-256 `3e9ce022...` | Same as EXP-20261206-004 | Same artifact | Direct evolution 0.7954 ± 0.0124 vs random 0.7871 ± 0.0146 accuracy; interval includes zero |
| EXP-20261206-005 | 2026-12-06 | 6 | Search foundation | Five-condition joint-search smoke check | Completed | `configs/search/cora_joint_search.yaml` | `8999076` + Phase 6 dirty state | `results/joint_search/cora_joint_graph_architecture_search_smoke_20261206T095433Z` | 40/40 candidates; zero failures; zero test evaluations |
| EXP-20261206-006 | 2026-12-06 | 6 | RQ1 | Joint evolution and four matched controls | Completed | `configs/search/cora_joint_search.yaml` | `8999076` + recorded Phase 6 dirty state | `results/joint_search/cora_joint_graph_architecture_search_20261206T095245Z` | 600/600 candidates; zero failures; no test access |
| TEST-20261206-003 | 2026-12-06 | 6 | RQ1 | Locked five-condition evaluation | Completed | Pre-test SHA-256 `a26771ad...` | Same as EXP-20261206-006 | Same artifact | Joint evolution 0.7407 accuracy at 64.1% edges; architecture-only 0.7984 at 100% |

## Compute estimate template (complete before approval)

```markdown
### EST-YYYYMMDD-NNN — Planned experiment name

- Related decision IDs / phase / RQ:
- Purpose and stopping rule:
- Methods and conditions:
- Datasets / split IDs:
- Number of independent search seeds:
- Candidates per run (population × generations, adjusted for elites/duplicates):
- Candidate-training epochs or steps:
- Final retraining runs and epochs:
- Estimated total candidate epochs/steps:
- Estimated CPU/GPU-hours and method used to estimate:
- Estimated peak RAM/VRAM and storage:
- Primary hard budget and enforcement mechanism:
- Search/final-training/inference costs kept separate: yes/no + explanation
- Approval and date:
```

## Search or training run template

```markdown
### EXP-YYYYMMDD-NNN — Short descriptive name

#### Identity and intent

- Date/time and timezone:
- Owner/operator:
- Phase and RQ:
- Hypothesis or purpose:
- Related decision IDs:
- Pre-run estimate ID and approval:
- Status: completed | failed | stopped | invalidated
- Reason if failed/stopped/invalidated:

#### Reproducibility

- Git commit and dirty-worktree description:
- Command/entry point:
- Resolved configuration path and checksum:
- Dataset name, source, version/checksum:
- Split policy and exact split ID/counts:
- Search seed(s):
- Model/training/data-loader seed(s):
- Perturbation/sparsification seed(s):
- Python, PyTorch, PyG, CUDA and dependency versions:
- Hardware, OS, CPU threads and device:
- Artifact path, schema version and checksum:

#### Protocol and information boundary

- Method / comparator:
- Graph encoding and edge-count convention:
- Architecture specification or search space:
- Training schedule and validation-selection rule:
- Fitness/objective with all coefficients and normalization references:
- Primary budget, consumed budget and stopping rule:
- Candidate fidelity, caching, inheritance or weight sharing:
- Allowed feature/topology information:
- Confirmation that test labels/metrics were unavailable to training/search:

#### Outcomes

- Training and validation metrics (state aggregation and units):
- Graph metrics, including retained unique-edge ratio:
- Representation-diversity metrics, if applicable:
- Search wall time and CPU/GPU time:
- Final retraining time (separate):
- Peak RAM/VRAM:
- Model parameters/FLOPs/latency/energy, if measured:
- Invalid, duplicate, repaired and cached candidates:
- Statistical summary and uncertainty:
- Raw observations (do not overinterpret):

#### Interpretation and audit

- Does the outcome support, contradict, or leave the hypothesis unresolved?
- Deviations from the approved protocol:
- Possible leakage, confounds, or validity threats:
- Unexpected behavior and unsuccessful attempts:
- Decision: retain | rerun | revise protocol | exclude (with reason)
- Follow-up action / decision-log update:
```

## Locked final-evaluation template

```markdown
### TEST-YYYYMMDD-NNN — Locked evaluation name

- Selection experiment IDs:
- Evidence that selection/configuration was frozen before test access:
- Selected candidate/configuration checksum:
- Retraining-from-scratch protocol and seeds:
- Dataset/split/test-mask ID:
- Number of test evaluations performed:
- Predictive metrics with uncertainty:
- Robustness metrics with uncertainty, if predeclared:
- Inference/deployment metrics:
- Search cost (referenced, not combined):
- Final-training cost:
- Limitations and deviations:
- Result artifact path and checksum:
```

## Incident/correction template

```markdown
### INC-YYYYMMDD-NNN — Issue title

- Affected experiment IDs:
- Date discovered:
- Description (bug, leakage risk, logging loss, protocol deviation, etc.):
- Impact on validity:
- Corrective action:
- Runs invalidated or requiring repetition:
- Related code change and decision-log entry:
```

## Recorded Phase 1 entries

### EST-20261205-001 — Five-seed Cora GCN baseline

- Related decision IDs / phase / RQ: D-003, D-004, D-005, D-009; Phase 1;
  reproducible training foundation rather than a comparative RQ.
- Purpose and stopping rule: establish the approved full-batch GCN baseline;
  stop each seed at 200 epochs or after 50 epochs without validation-loss
  improvement.
- Methods and conditions: two-layer GCN, CPU, deterministic algorithms, one
  thread, public Cora split, validation-loss checkpoint selection.
- Datasets / split IDs: PyG Planetoid Cora public split; 140 train, 500
  validation, 1,000 test, and 1,068 unassigned nodes.
- Number of independent seeds: five (`11`, `22`, `33`, `44`, `55`).
- Candidate-training epochs or steps: not a search; at most 200 epochs per seed.
- Final training runs and epochs: five runs, at most 1,000 total epochs.
- Estimated total candidate epochs/steps: not applicable; 1,000 maximum baseline
  training epochs.
- Estimated CPU/GPU-hours and method used to estimate: less than one CPU minute
  (less than 0.017 CPU-hours), extrapolated conservatively from a 2-epoch smoke
  run taking 0.056 seconds; no GPU.
- Estimated peak RAM/VRAM and storage: approximately 350 MiB RAM, no VRAM, and
  less than 1 MiB result storage, based on the smoke artifact.
- Primary hard budget and enforcement mechanism: five seeds × 200 epochs maximum,
  enforced by the versioned configuration and training loop; patience 50.
- Search/final-training/inference costs kept separate: yes; no search occurs in
  Phase 1, training wall time and inference latency are separate fields.
- Approval and date: D-009 records group approval; the operator proceeded on
  2026-12-05 after reviewing this estimate in the repository conversation.

### EXP-20261205-001 — Five-seed Cora GCN training and validation

#### Identity and intent

- Date/time and timezone: 2026-12-05 16:47:05–16:47:20 Africa/Nairobi (UTC+03:00).
- Owner/operator: `tsigemariam`.
- Phase and RQ: Phase 1; reproducible foundation, not a comparative RQ.
- Hypothesis or purpose: verify that the approved GCN protocol completes across
  five predeclared seeds with validation-only checkpoint selection and auditable
  uncertainty/runtime records.
- Related decision IDs: D-003, D-004, D-005, D-009.
- Pre-run estimate ID and approval: EST-20261205-001; approved as recorded above.
- Status: completed.
- Reason if failed/stopped/invalidated: not applicable.

#### Reproducibility

- Git commit and dirty-worktree description: base commit
  `d623f451b93465557e1cb391cf97ccd5356bc0a0`; the manifest records the complete
  dirty status. The Phase 1 implementation and documents were uncommitted, so the
  commit alone does not reconstruct this run.
- Command/entry point: `env -u PYTHONPATH .venv/bin/run-cora-baseline --config configs/baseline/cora_gcn.yaml`.
- Resolved configuration path and checksum:
  `results/baseline/cora_gcn_public_split_20261205T134705Z/resolved_config.json`;
  SHA-256 `073100e57766cb52b1ab962e76f8921cc3192002a93651e435c094323747613e`.
  Source configuration SHA-256:
  `dbcba04d7bc3cbd42fe006b10f3e994ea09ddc40052627c8de9a98938fa9fa02`.
- Dataset name, source, version/checksum: PyG Planetoid Cora; all eight approved
  raw-file SHA-256 values and processed-file SHA-256
  `1ac38ca581468b1c24a6a14ca30f735f384ff8c643b781c657c3d476e382413f`
  are stored in `manifest.json` and checked by the loader.
- Split policy and exact split ID/counts: canonical public split; 140 train, 500
  validation, 1,000 test, 1,068 unassigned.
- Search seed(s): not applicable.
- Model/training/data-loader seed(s): `11`, `22`, `33`, `44`, `55`; full-batch
  loading has no stochastic data-loader process.
- Perturbation/sparsification seed(s): not applicable.
- Python, PyTorch, PyG, CUDA and dependency versions: Python 3.10.12, PyTorch
  2.6.0+cpu, PyG 2.8.1, NumPy 2.2.6, SciPy 1.15.3, PyYAML 6.0.4; CUDA absent.
- Hardware, OS, CPU threads and device: x86_64, WSL2 Linux 6.6.87.2, one PyTorch
  thread, CPU. The platform did not expose a more specific processor model.
- Artifact path, schema version and checksum:
  `results/baseline/cora_gcn_public_split_20261205T134705Z`; implicit initial
  JSON schema (no explicit schema-version field); deterministic artifact-set
  SHA-256 `e9213d051da90be15a7b2e905748e156c0fe1f02a479828326cdd8e98114ae69`.

#### Protocol and information boundary

- Method / comparator: standard two-layer full-batch GCN baseline; no comparator.
- Graph encoding and edge-count convention: unchanged Cora input graph; 10,556
  directed stored entries, 5,278 unique undirected edges, no duplicates or input
  self-loops. Reverse pairs define symmetry; GCN-generated self-loops are excluded
  from input-edge counts.
- Architecture specification or search space: fixed 1,433→16→7 GCN with ReLU,
  dropout 0.5, normalized adjacency, cached normalization, and GCN self-loops;
  23,063 parameters; no search space.
- Training schedule and validation-selection rule: Adam, learning rate 0.01,
  weight decay 0.0005, maximum 200 epochs, patience 50, `min_delta=0`; minimum
  validation loss selects the frozen in-memory checkpoint.
- Fitness/objective with all coefficients and normalization references: not a
  search; cross-entropy trains weights and validation cross-entropy selects the
  checkpoint.
- Primary budget, consumed budget and stopping rule: maximum 1,000 epochs; all
  five runs reached 200 epochs (1,000 consumed). Selected epochs ranged from 196
  to 200; no run triggered early stopping.
- Candidate fidelity, caching, inheritance or weight sharing: not applicable;
  independent initialization/training per seed, with cached GCN normalization only.
- Allowed feature/topology information: full Cora feature matrix and topology are
  used transductively in full-batch propagation; only training labels enter
  gradient updates and only validation labels enter checkpoint selection.
- Confirmation that test labels/metrics were unavailable to training/search:
  confirmed by the training API/tests and manifest flag
  `test_metrics_used_for_training_or_selection=false`.

#### Outcomes

- Training and validation metrics (mean ± sample SD across five seeds): frozen
  training accuracy 0.9986 ± 0.0032, training macro-F1 0.9986 ± 0.0032, training
  loss 0.2470 ± 0.0144; validation accuracy 0.7916 ± 0.0043, validation macro-F1
  0.7805 ± 0.0021, validation loss 0.8208 ± 0.0136.
- Graph metrics: retained unique-edge ratio 1.0; 5,278 unique undirected input
  edges, 10,556 stored directed entries, zero input self-loops.
- Representation-diversity metrics: not applicable in Phase 1.
- Search wall time and CPU/GPU time: no search; experiment elapsed wall time
  15.02 seconds and summed training wall time 13.85 seconds; separate CPU time was
  not measured; no GPU.
- Final retraining time: no separate post-search retraining; these five independent
  baseline training runs are the final Phase 1 runs.
- Peak RAM/VRAM: process maximum resident set 340,156 KiB (approximately 332 MiB);
  no VRAM.
- Model parameters/FLOPs/latency/energy: 23,063 parameters; median full-graph
  inference latency mean 3.9011 ms with sample SD 1.0944 ms across seeds; FLOPs
  and energy not measured.
- Invalid, duplicate, repaired and cached candidates: not applicable; no search.
- Statistical summary and uncertainty: five independent predeclared seeds; sample
  standard deviations reported above. No confidence interval or hypothesis test
  is claimed.
- Raw observations: all five runs completed. Best validation epochs were 196,
  200, 197, 198, and 200. These are baseline observations, not evidence of
  superiority.

#### Interpretation and audit

- Does the outcome support, contradict, or leave the hypothesis unresolved? It
  supports operational readiness of the Phase 1 baseline only.
- Deviations from the approved protocol: none observed in the resolved config.
- Possible leakage, confounds, or validity threats: transductive propagation uses
  all-node features/topology as declared. The dirty worktree prevents reconstruction
  from the recorded commit alone. Test results must not be used for later tuning.
- Unexpected behavior and unsuccessful attempts: an earlier smoke attempt failed
  because SciPy was undeclared; the dependency was added before this run. No full
  baseline attempt failed.
- Decision: retain.
- Follow-up action / decision-log update: obtain group review; commit/freeze the
  Phase 1 implementation before treating a clean-checkout reproduction as proven.

### TEST-20261205-001 — Locked Cora baseline evaluation

- Selection experiment IDs: EXP-20261205-001.
- Evidence that selection/configuration was frozen before test access: the source
  and resolved configuration checksums are recorded above; each seed checkpoint
  was selected by minimum validation loss before the runner requested test indices
  and targets. The manifest records one test evaluation per seed and none used for
  training or selection.
- Selected candidate/configuration checksum: resolved configuration SHA-256
  `073100e57766cb52b1ab962e76f8921cc3192002a93651e435c094323747613e`.
- Retraining-from-scratch protocol and seeds: five independent from-scratch runs
  using seeds `11`, `22`, `33`, `44`, and `55`; each run evaluated its frozen
  validation-selected checkpoint without an additional retraining stage.
- Dataset/split/test-mask ID: PyG Planetoid Cora public split; 1,000-node test mask;
  raw and processed checksums are recorded in EXP-20261205-001 and the manifest.
- Number of test evaluations performed: five total, exactly one per seed.
- Predictive metrics with uncertainty (mean ± sample SD): accuracy 0.8132 ± 0.0061,
  macro-F1 0.8019 ± 0.0065, cross-entropy loss 0.7849 ± 0.0124. Accuracy range
  0.8030–0.8180; macro-F1 range 0.7911–0.8061.
- Robustness metrics with uncertainty: not part of Phase 1.
- Inference/deployment metrics: 23,063 parameters; full-graph CPU median latency
  mean 3.9011 ± 1.0944 ms across seeds (30 measured passes per seed after five
  warmups).
- Search cost: none.
- Final-training cost: 13.85 seconds summed training wall time; 15.02 seconds total
  experiment wall time; maximum process RSS approximately 332 MiB.
- Limitations and deviations: no benchmark-superiority claim; five seeds provide
  sample SD but no inferential interval. The working tree was dirty and checkpoints
  were not saved; seed JSON histories and aggregate metrics were saved. CPU timing
  is specific to this WSL2 environment.
- Result artifact path and checksum:
  `results/baseline/cora_gcn_public_split_20261205T134705Z`; artifact-set SHA-256
  `e9213d051da90be15a7b2e905748e156c0fe1f02a479828326cdd8e98114ae69`;
  manifest SHA-256
  `e41d0f0a67afbcb16dbd938ee7899d5b2b2977b0b440f25fae692e5fdfb0d9f1`.

### INC-20261205-001 — Missing SciPy dependency in initial smoke check

- Affected experiment IDs: smoke-only artifact
  `cora_gcn_public_split_smoke_20261205T132539Z`; no reportable baseline run.
- Date discovered: 2026-12-05.
- Description: PyG downloaded the Cora raw files but processing failed with
  `ModuleNotFoundError: No module named 'scipy'` because SciPy was not declared.
- Impact on validity: no metrics or test evaluation were produced; the completed
  full baseline is unaffected.
- Corrective action: declared `scipy>=1.10,<2`, installed SciPy 1.15.3, included
  its version in environment capture, and repeated smoke checks successfully.
- Runs invalidated or requiring repetition: only the incomplete smoke attempt;
  later smoke checks and EXP-20261205-001 completed after the fix.
- Related code change and decision-log entry: `pyproject.toml` and environment
  reporting updated; no scientific-protocol decision changed.

### EST-20261205-002 — Moderate Phase 2 reference sparsification grid

- Related decision IDs / phase / RQ: D-003, D-004, D-005, D-009, D-010;
  Phase 2; reference evidence for later RQ1 comparisons.
- Purpose and stopping rule: compare full-graph, random, cosine-feature, and
  Jaccard-neighborhood retention under the frozen D-010 grid. Each model stops at
  200 epochs or after 50 epochs without validation-loss improvement; the complete
  experiment stops after exactly 180 trained models or on any unhandled failure.
- Methods and conditions: one shared 100% graph; three methods at 90%, 75%, 50%,
  25%, and 10%; five random graph seeds where applicable; five model seeds.
- Datasets / split IDs: checksum-validated PyG Planetoid Cora public split; 140
  train, 500 validation, 1,000 test, and 1,068 unassigned nodes.
- Number of independent search seeds: no search; five graph seeds for stochastic
  sparsification and five model seeds in a full factorial random design.
- Candidates per run: 36 graph conditions and 180 trained models total.
- Candidate-training epochs or steps: at most 200 epochs per trained model.
- Final retraining runs and epochs: no search/retraining stage; these are 180
  independent reference-condition fits, at most 36,000 epochs total.
- Estimated total candidate epochs/steps: 36,000 maximum epochs.
- Estimated CPU/GPU-hours and method used to estimate: approximately 10–20 CPU
  minutes (0.17–0.33 CPU-hours), extrapolating the Phase 1 mean of 2.77 training
  seconds per 200-epoch fit and allowing additional scoring, inference, and JSON
  reporting overhead; no GPU.
- Estimated peak RAM/VRAM and storage: approximately 350 MiB RAM, no VRAM, and
  less than 30 MiB result storage, based on Phase 1 and the successful Phase 2
  smoke artifact.
- Primary hard budget and enforcement mechanism: the versioned configuration
  fixes conditions/seeds; the runner asserts the expected training-run count and
  the trainer enforces 200 epochs and patience 50.
- Search/final-training/inference costs kept separate: yes; no search occurs,
  preprocessing, model training, and inference latency have separate fields.
- Approval and date: explicitly approved by the user as the “moderate Phase 2
  protocol” on 2026-12-05; implementation smoke grid completed without test access.

### EXP-20261205-002 — Moderate Phase 2 reference sparsification grid

#### Identity and intent

- Date/time and timezone: 2026-12-05 17:23:19–17:30:55 Africa/Nairobi (UTC+03:00).
- Owner/operator: `tsigemariam`, with repository-agent orchestration.
- Phase and RQ: Phase 2; reference evidence for later RQ1 comparisons.
- Hypothesis or purpose: quantify predictive and structural behavior as fixed-GCN
  Cora input edges are retained randomly or by label-free feature/topology scores.
- Related decision IDs: D-003, D-004, D-005, D-009, D-010.
- Pre-run estimate ID and approval: EST-20261205-002; explicitly approved.
- Status: completed.
- Reason if failed/stopped/invalidated: not applicable; all conditions completed.

#### Reproducibility

- Git commit and dirty-worktree description: base commit
  `d70080e7d2c3ea7e93376c53e986bbb2bba34c03`; the manifest records every Phase 2
  modified/untracked path. The implementation must be committed before the base
  revision alone can reproduce this run.
- Command/entry point: `env -u PYTHONPATH .venv/bin/run-cora-sparsification --config configs/sparsification/cora_reference.yaml`.
- Resolved configuration path and checksum:
  `results/sparsification/cora_reference_sparsification_20261205T142319Z/resolved_config.json`;
  SHA-256 `2436cf938693fb6fb11c5c5f3d79976808549b153a05cdaf099d904e407c1668`.
  Source config SHA-256:
  `12a69cd4138c398156dedaaf1fd9da7e9782e6b26a906ec4028c868de6b18b37`.
- Dataset name, source, version/checksum: the same checksum-validated PyG Planetoid
  Cora public dataset as EXP-20261205-001; all raw and processed hashes are in the
  Phase 2 manifest.
- Split policy and exact split ID/counts: public split; 140 train, 500 validation,
  1,000 test, and 1,068 unassigned nodes.
- Search seed(s): no search. Random graph seeds `101`, `202`, `303`, `404`, `505`.
- Model/training/data-loader seed(s): `11`, `22`, `33`, `44`, `55`; full-batch
  training has no stochastic data-loader process.
- Perturbation/sparsification seed(s): the five graph seeds above for random;
  cosine and Jaccard ranking are deterministic.
- Python, PyTorch, PyG, CUDA and dependency versions: Python 3.10.12, PyTorch
  2.6.0+cpu, PyG 2.8.1, NumPy 2.2.6, SciPy 1.15.3, PyYAML 6.0.4; CUDA absent.
- Hardware, OS, CPU threads and device: x86_64 WSL2 Linux 6.6.87.2, one PyTorch
  thread, CPU; specific processor model unavailable from the environment.
- Artifact path, schema version and checksum:
  `results/sparsification/cora_reference_sparsification_20261205T142319Z`;
  schema `phase2-v1`; 218 files; artifact-set SHA-256
  `c63e3cbb0b6a386f5fae005ca5a92fee48c4dff6a6f37d0ab67e430b2b8c0a8b`;
  manifest SHA-256
  `52b8a5603b2bf1b4e9f2074c43f117334cd0e2464b0452347bf2b9918135a4e2`.

#### Protocol and information boundary

- Method / comparator: shared full graph; random retention; endpoint cosine
  feature similarity; endpoint open-neighborhood Jaccard similarity.
- Graph encoding and edge-count convention: one canonical `(min(u,v), max(u,v))`
  decision per observed non-self-loop undirected edge, decoded into two directions;
  no connectivity repair; GCN self-loops remain model operations.
- Architecture specification or search space: fixed Phase 1 GCN; no architecture
  search.
- Training schedule and validation-selection rule: the Phase 1 Adam/200-epoch/
  patience-50 protocol; minimum validation loss selects each frozen checkpoint.
- Fitness/objective: no search objective; predictive and structural metrics are
  outcomes, not a combined score.
- Primary budget, consumed budget and stopping rule: 36 graph conditions and 180
  trained models completed; at most 200 epochs each; no retry or exclusion.
- Candidate fidelity, caching, inheritance or weight sharing: independent model
  initialization/training per record; cached adjacency normalization within one
  model only; no inheritance or cross-condition weight sharing.
- Allowed feature/topology information: random samples the observed edge set;
  cosine uses all-node row-normalized features on observed edges; Jaccard uses full
  observed topology. No scorer accepts labels or split masks.
- Confirmation that test labels/metrics were unavailable to training/search:
  confirmed. The manifest flag is false, every training history is test-free, and
  each frozen model has exactly one post-selection test evaluation.

#### Outcomes

- Training and validation metrics: the full graph had validation accuracy
  0.7916 ± 0.0043. At 90% retention, random, cosine, and Jaccard had 0.7863 ±
  0.0031, 0.7568 ± 0.0058, and 0.7892 ± 0.0059 respectively. All retention-level
  results are tabulated in `docs/PHASE_2_SUMMARY.md` and the manifest.
- Graph metrics: all requested counts were exact. Isolates/components increased as
  retention fell; at 50%, mean isolates were 505.8 random, 529 cosine, and 1,239
  Jaccard. Full tables include largest-component size.
- Representation-diversity metrics: not part of Phase 2.
- Search wall time and CPU/GPU time: no search; total wall time 456.24 seconds and
  summed model-training wall time 428.48 seconds; separate CPU time not measured;
  no GPU.
- Final retraining time: no search or separate retraining stage.
- Peak RAM/VRAM: process maximum RSS 609,912 KiB (approximately 596 MiB); no VRAM.
- Model parameters/FLOPs/latency/energy: fixed 23,063-parameter GCN; inference
  latency is stored per model and aggregated per condition; FLOPs/energy unmeasured.
- Invalid, duplicate, repaired and cached candidates: no candidates/search;
  symmetry and duplicate invariants passed; connectivity was deliberately not
  repaired.
- Statistical summary and uncertainty: five model-seed marginal means define the
  primary mean, sample SD, and 95% t interval. Random graph-seed marginal summaries
  and paired deltas from the full graph are stored separately.
- Raw observations: the 180 JSON records and 36 graph-condition records completed.
  No sparse condition matched the full graph's observed mean test accuracy; this
  is a Cora/fixed-GCN observation, not a general method ranking.

#### Interpretation and audit

- Does the outcome support, contradict, or leave the hypothesis unresolved? It
  supports the operational validity of the Phase 2 graph utilities and shows a
  measurable accuracy–retention/fragmentation trade-off. It does not answer the
  later joint-search hypothesis.
- Deviations from the approved protocol: none in the completed full grid.
- Possible leakage, confounds, or validity threats: the study is transductive and
  uses all-node features/topology as declared; Cora is small; only one fixed GCN is
  used; future search choices must not be tuned to locked test outcomes.
- Unexpected behavior and unsuccessful attempts: none in the full run. Jaccard
  retention produced substantially more isolates than the other methods at the
  same edge count, an observed outcome retained for later interpretation.
- Decision: retain.
- Follow-up action / decision-log update: group review Phase 2, commit/freeze the
  implementation, and approve a formal Phase 3 architecture grammar before coding.

### TEST-20261205-002 — Locked Phase 2 predictive evaluation

- Selection experiment IDs: EXP-20261205-002.
- Evidence that selection/configuration was frozen before test access: D-010 and
  source/resolved configuration checksums freeze all methods, ratios, graph seeds,
  and model seeds. A no-test smoke grid passed before the full command. Test values
  were computed only after each validation-selected checkpoint was frozen.
- Selected candidate/configuration checksum: no candidate was selected; all 180
  predeclared conditions were evaluated. Resolved configuration SHA-256
  `2436cf938693fb6fb11c5c5f3d79976808549b153a05cdaf099d904e407c1668`.
- Retraining-from-scratch protocol and seeds: every condition/model-seed pair was
  trained independently from scratch; random graph conditions crossed five graph
  seeds with five model seeds.
- Dataset/split/test-mask ID: checksum-validated Planetoid Cora public split;
  1,000-node test mask.
- Number of test evaluations performed: 180 total, exactly one per trained model.
- Predictive metrics with uncertainty: full tables are in
  `docs/PHASE_2_SUMMARY.md`. Full-graph accuracy was 0.8132 ± 0.0061. The highest
  observed sparse mean was random 90% at 0.8020 ± 0.0053; its paired change from
  full was −0.0112 with 95% t interval [−0.0153, −0.0072].
- Robustness metrics with uncertainty: not part of Phase 2.
- Inference/deployment metrics: per-condition inference latency and the fixed
  23,063 parameters are recorded; retained-edge count/ratio and structural metrics
  are deployment-relevant outcomes, not a search objective here.
- Search cost: none.
- Final-training cost: 428.48 seconds summed training wall time; 456.24 seconds
  total experiment wall time; peak process RSS approximately 596 MiB.
- Limitations and deviations: five model seeds, one small transductive graph, one
  architecture, simple reference scorers, no connectivity repair, and no
  multiplicity-adjusted hypothesis tests. Test outcomes cannot tune later phases.
- Result artifact path and checksum: same artifact and checksums as
  EXP-20261205-002.

### EST-20261206-001 — Exhaustive Phase 3 architecture validation

- Related decision IDs / phase / RQ: D-003, D-004, D-009, D-011; Phase 3;
  architecture-space correctness before Phase 4 search.
- Purpose and stopping rule: instantiate every legal D-011 architecture and run
  one Cora CPU forward/backward pass using training labels only; complete all
  2,025 specifications and fail the gate if any specification fails.
- Methods and conditions: deterministic enumeration of the frozen heterogeneous
  GCN/GraphSAGE/GAT grammar; no optimization step, validation selection, or test
  evaluation.
- Datasets / split IDs: checksum-validated Planetoid Cora public split; only the
  140 training labels enter the smoke loss.
- Number of independent search seeds: no search; deterministic validation seed 311.
- Candidates per run: 2,025 architecture specifications.
- Candidate-training epochs or steps: one forward/backward pass per specification;
  no optimizer step.
- Final retraining runs and epochs: not applicable.
- Estimated total candidate epochs/steps: 2,025 forward/backward checks.
- Estimated CPU/GPU-hours and method used to estimate: approximately 2–4 CPU
  minutes (0.03–0.07 CPU-hours), extrapolated from a five-specification real-Cora
  smoke mean of 0.060 seconds plus model construction and incremental JSON writes;
  no GPU.
- Estimated peak RAM/VRAM and storage: below approximately 700 MiB RAM, no VRAM,
  and below 10 MiB result storage.
- Primary hard budget and enforcement mechanism: exact deterministic enumeration
  count 2,025, checked independently by the cardinality formula and runner.
- Search/final-training/inference costs kept separate: no search, final training,
  or inference benchmark occurs; per-specification validation time is recorded.
- Approval and date: user directed immediate Phase 3 implementation on 2026-12-06
  using the previously proposed moderate grammar; representative smoke passed 5/5.

### EXP-20261206-001 — Exhaustive Phase 3 architecture-space validation

#### Identity and intent

- Date/time and timezone: 2026-12-06 10:46:16–10:47:51 Africa/Nairobi (UTC+03:00).
- Owner/operator: `tsigemariam`, with repository-agent orchestration.
- Phase and RQ: Phase 3; search-space foundation rather than a predictive RQ.
- Hypothesis or purpose: demonstrate that every legal architecture in D-011 builds,
  produces Cora logits, computes a training-only loss, and backpropagates through
  every parameter before the space is exposed to Phase 4 search.
- Related decision IDs: D-003, D-004, D-009, D-011.
- Pre-run estimate ID and approval: EST-20261206-001; approved as recorded above.
- Status: completed.
- Reason if failed/stopped/invalidated: not applicable; zero failures.

#### Reproducibility

- Git commit and dirty-worktree description: base commit
  `d70080e7d2c3ea7e93376c53e986bbb2bba34c03`; the manifest records the uncommitted
  Phase 2 and Phase 3 state, so this base commit alone cannot reconstruct the run.
- Command/entry point: `env -u PYTHONPATH .venv/bin/validate-cora-architectures --config configs/architecture/cora_space_validation.yaml`.
- Resolved configuration path and checksum: configuration is embedded in the
  manifest; source config SHA-256
  `338f8a740c0368c074962fcf4d9641a20b1a3dae94d0dabd07b198901a89ab25`.
- Dataset name, source, version/checksum: checksum-validated PyG Planetoid Cora;
  complete hashes are embedded in the manifest.
- Split policy and exact split ID/counts: public split; only 140 training labels
  enter the backward-pass loss. Validation and test labels/metrics are unused.
- Search seed(s): no search; deterministic validation seed 311.
- Model/training/data-loader seed(s): seed 311 controls the deterministic sequence
  of model initializations/dropout; no data loader.
- Perturbation/sparsification seed(s): not applicable; full Cora graph.
- Python, PyTorch, PyG, CUDA and dependency versions: captured in the manifest;
  Python 3.10.12, PyTorch 2.6.0+cpu, PyG 2.8.1, CUDA absent.
- Hardware, OS, CPU threads and device: x86_64 WSL2 Linux, one PyTorch thread, CPU.
- Artifact path, schema version and checksum:
  `results/architecture_validation/cora_architecture_space_validation_20261206T074616Z`;
  schema `phase3-validation-v1`; manifest SHA-256
  `bd56cd4b122c7c885954cf736e4f99d700bb1a27b649e2409e34e590aabe9995`;
  artifact-set SHA-256
  `0455d36c7ab8c74b8c20fa7ce1f1498e59a01176cb25268babca81ab8bc12210`.

#### Protocol and information boundary

- Method / comparator: exhaustive deterministic validation; no comparator.
- Graph encoding and edge-count convention: unchanged full Cora graph; architecture
  validation does not modify input edges.
- Architecture specification or search space: D-011 heterogeneous GCN/GraphSAGE/
  GAT grammar; depths 2–4, hidden widths 16/32/64, dropout 0/0.3/0.5, residual off
  or on where legal; exact cardinality 2,025.
- Training schedule and validation-selection rule: one forward/backward pass per
  architecture, no optimizer step, checkpoint selection, or metric selection.
- Fitness/objective: none; training cross-entropy exists only to verify gradients.
- Primary budget, consumed budget and stopping rule: exactly 2,025 specifications;
  all were consumed and checked.
- Candidate fidelity, caching, inheritance or weight sharing: independently built
  models, no cross-model caching, inheritance, sharing, or optimization.
- Allowed feature/topology information: full transductive Cora features/topology;
  only training labels enter loss.
- Confirmation that test labels/metrics were unavailable to training/search: no
  search and no validation/test label or metric access, confirmed by manifest.

#### Outcomes

- Training and validation metrics: no predictive training/validation result is
  claimed; single-pass losses are diagnostic only.
- Graph metrics: unchanged Phase 1 full graph.
- Representation-diversity metrics: not measured.
- Search wall time and CPU/GPU time: no search; 95.08 seconds wall time, CPU only.
- Final retraining time: not applicable.
- Peak RAM/VRAM: recorded in manifest; no VRAM.
- Model parameters/FLOPs/latency/energy: parameters ranged 23,063–200,903;
  directed edge-message proxy ranged 21,112–172,432; FLOPs/latency/energy were not
  measured in this validation.
- Invalid, duplicate, repaired and cached candidates: all 2,025 encodings unique;
  zero legal specifications failed; invalid encodings are rejected by unit tests.
- Statistical summary and uncertainty: not a repeated predictive experiment;
  mean per-specification forward/backward time 0.0462 seconds, SD 0.0283.
- Raw observations: 81 two-layer, 486 three-layer, and 1,458 four-layer specs;
  1,053 residual-off and 972 residual-on specs; every output was `[2708, 7]` with
  finite logits/loss and gradients for every trainable parameter.

#### Interpretation and audit

- Does the outcome support, contradict, or leave the hypothesis unresolved? It
  satisfies the Phase 3 architecture-validity gate and supports beginning Phase 4;
  it says nothing about which architecture is predictively best.
- Deviations from the approved protocol: none observed.
- Possible leakage, confounds, or validity threats: diagnostic losses share one
  deterministic initialization stream and are not comparable performance results.
  The working tree must be committed for revision-level reproducibility.
- Unexpected behavior and unsuccessful attempts: none in the exhaustive run.
- Decision: retain.
- Follow-up action / decision-log update: commit/freeze Phases 2–3 and approve the
  matched evolutionary/random Phase 4 budget and candidate-training fidelity.

### EST-20261206-002 — Matched Phase 4 architecture search

- Related decision IDs / phase / RQ: D-003, D-004, D-006, D-009, D-011, D-012;
  Phase 4; architecture-only evolutionary versus random reference for RQ1.
- Purpose and stopping rule: compare evolution and uniform random search under
  identical 40-unique-candidate budgets for three outer seeds, then retrain only
  the pre-test-frozen winners under the full protocol.
- Methods and conditions: evolution and random; full Cora graph; exact D-011
  architecture space; validation-loss fitness; no test access during search.
- Datasets / split IDs: checksum-validated Planetoid Cora public split.
- Number of independent search seeds: three (`401`, `402`, `403`).
- Candidates per run: 40 unique architectures × two methods × three seeds = 240.
- Candidate-training epochs or steps: at most 60 epochs with patience 15.
- Final retraining runs and epochs: six selected method/outer-seed winners × three
  evaluation seeds = 18 runs, at most 200 epochs with patience 50.
- Estimated total candidate epochs/steps: 14,400 candidate epochs plus 3,600 final
  retraining epochs maximum.
- Estimated CPU/GPU-hours and method used to estimate: approximately 15–25 CPU
  minutes (0.25–0.42 CPU-hours), scaling the successful 24-candidate/two-epoch
  Cora smoke and Phase 1 full-training measurements; no GPU.
- Estimated peak RAM/VRAM and storage: below approximately 700 MiB RAM, no VRAM,
  and below 30 MiB JSON artifacts.
- Primary hard budget and enforcement mechanism: exactly 40 unique evaluations per
  method/outer seed; search code rejects duplicates and terminates on evaluation
  count, independent of generations or cache events.
- Search/final-training/inference costs kept separate: yes; search-run time and
  candidate epochs, final-fit time, and inference latency have distinct fields.
- Approval and date: user instructed immediate Phase 4 execution on 2026-12-06
  after reviewing the matched moderate protocol; no-test smoke passed 24/24.

### INC-20261206-001 — Concurrent Phase 4 sessions invalidated first full attempt

- Affected experiment IDs: incomplete artifact
  `cora_architecture_search_20261206T080656Z`.
- Date discovered: 2026-12-06.
- Description: a monitoring interruption left the original unified command session
  alive even though it disappeared from the visible process listing. A resume was
  started against the same output directory, so two deterministic processes
  trained the same frozen searches concurrently and atomically replaced identical
  per-run filenames. The pre-test checksum guard stopped the resumed process; the
  stale process was then explicitly interrupted.
- Impact on validity: both processes produced identical selected encodings and
  validation fitness values, but shared CPU contention invalidates search-time
  measurements. The stale process also completed ten of eighteen locked final
  evaluations before interruption. No result from this attempt will be reported.
- Corrective action: retained the artifact, marked the entire attempt invalid,
  added an OS-level exclusive file lock to prevent concurrent writers, and require
  a clean new experiment ID for the reportable rerun.
- Runs invalidated or requiring repetition: all six searches and final evaluations
  under `cora_architecture_search_20261206T080656Z` are invalidated and rerun.
- Related code change and decision-log entry: exclusive `fcntl` lock added to the
  Phase 4 runner; D-012 protocol is unchanged.

### EXP-20261206-002 — Matched Phase 4 architecture search

#### Identity and intent

- Date/time and timezone: 2026-12-06 11:46:56–12:05:29 Africa/Nairobi (UTC+03:00).
- Owner/operator: `tsigemariam`, with repository-agent orchestration.
- Phase and RQ: Phase 4; architecture-only ablation supporting later RQ1.
- Hypothesis or purpose: test whether evolution finds better validation-selected
  architectures than uniform random search under the same architecture space,
  information, candidate fidelity, outer seeds, and unique-candidate budget.
- Related decision IDs: D-003, D-004, D-006, D-009, D-011, D-012.
- Pre-run estimate ID and approval: EST-20261206-002; approved as recorded above.
- Status: completed.
- Reason if failed/stopped/invalidated: not applicable. The separate earlier
  attempt is invalidated in INC-20261206-001 and contributes no result.

#### Reproducibility

- Git commit and dirty-worktree description: base commit
  `d70080e7d2c3ea7e93376c53e986bbb2bba34c03`; manifest captures the uncommitted
  Phase 2–4 state. This base commit alone cannot reconstruct the run.
- Command/entry point: `env -u PYTHONPATH .venv/bin/run-cora-architecture-search --config configs/search/cora_architecture_search.yaml`.
- Resolved configuration path and checksum:
  `results/architecture_search/cora_architecture_search_20261206T084656Z/resolved_config.json`;
  SHA-256 `97323cd7dfb1817783ec24f0bbe36849565efc237d24906e16f6a34a03eef1b9`.
  Source config SHA-256:
  `797c668726eca780d036858c29893582a54fbce482ba0e38a690171d3d58821c`.
- Dataset name, source, version/checksum: checksum-validated PyG Planetoid Cora;
  complete hashes are embedded in the manifest.
- Split policy and exact split ID/counts: public split; 140 train, 500 validation,
  1,000 test, and 1,068 unassigned nodes.
- Search seed(s): outer seeds `401`, `402`, `403` for both methods.
- Model/training/data-loader seed(s): candidate seeds deterministically derived from
  outer seed plus encoding; final retraining seeds `501`, `502`, `503`; no loader.
- Perturbation/sparsification seed(s): not applicable; full graph fixed.
- Python, PyTorch, PyG, CUDA and dependency versions: captured in manifest; Python
  3.10.12, PyTorch 2.6.0+cpu, PyG 2.8.1, CUDA absent.
- Hardware, OS, CPU threads and device: x86_64 WSL2 Linux, one PyTorch thread, CPU.
- Artifact path, schema version and checksum:
  `results/architecture_search/cora_architecture_search_20261206T084656Z`;
  schema `phase4-v1`; manifest SHA-256
  `0fe0e2d5fa21ef2f736d85dcc1450fa1a0afd7c66aaad68d3549e389c0bb46d1`;
  artifact-set SHA-256
  `40207cd36b86395a43e9fc41492eebd5635c21b1ddb68c0de65b4fd380022ce8`.

#### Protocol and information boundary

- Method / comparator: population-based evolution versus uniform random sampling
  without replacement.
- Graph encoding and edge-count convention: no graph encoding; unchanged full Cora
  graph for every candidate.
- Architecture specification or search space: exact 2,025-spec D-011 grammar.
- Training schedule and validation-selection rule: candidates train for at most 60
  epochs/patience 15; minimum validation loss is fitness. Candidate checkpointing
  uses validation loss only.
- Fitness/objective: validation cross-entropy only; no parameter or message-cost
  penalty.
- Primary budget, consumed budget and stopping rule: exactly 40 unique candidate
  evaluations × two methods × three outer seeds = 240/240 completed.
- Candidate fidelity, caching, inheritance or weight sharing: no inheritance or
  weight sharing. Evolution rejects duplicates and records cache hits; candidate
  weights train independently under deterministic derived seeds.
- Allowed feature/topology information: full transductive features/topology and
  train/validation labels under their declared roles.
- Confirmation that test labels/metrics were unavailable to training/search:
  confirmed by 240 zero-test candidate records and test-free histories. Six winners
  were frozen in `pretest_selection.json` before locked evaluation; SHA-256
  `3fda50cc2f319925c1a121c2774f44cdd8adf70b2afc94ff4f41989770913b0e`.

#### Outcomes

- Training and validation metrics: evolution's mean best candidate validation loss
  was 0.6261 ± 0.0329; random's was 0.6523 ± 0.0172. Paired evolution-minus-random
  difference −0.0262, 95% t interval [−0.1299, 0.0776].
- Graph metrics: unchanged full Cora graph.
- Representation-diversity metrics: population encoding diversity is logged per
  generation; node-representation diversity is not a Phase 4 measure.
- Search wall time and CPU/GPU time: summed search-run wall time 714.25 seconds;
  candidate-training wall time 700.14 seconds; CPU only.
- Final retraining time: reported separately in TEST-20261206-001.
- Peak RAM/VRAM: process maximum RSS 533,124 KiB (approximately 521 MiB); no VRAM.
- Model parameters/FLOPs/latency/energy: winner costs stored individually;
  architecture parameters/message proxy reported; FLOPs/energy unmeasured.
- Invalid, duplicate, repaired and cached candidates: zero candidate failures;
  evolution recorded nine duplicate/cache events and 46 repair operations; random
  sampled without replacement and had zero duplicate/cache/repair events.
- Statistical summary and uncertainty: three matched outer seeds; means, sample
  SDs, and 95% t intervals. Candidate evaluation count is matched, while early
  stopping yielded 5,783 evolution versus 5,660 random candidate epochs.
- Raw observations: six complete search-run JSON files contain every encoding,
  fitness, history, epoch count, trace, elite, diversity, duplicate, repair, and
  best-so-far event.

#### Interpretation and audit

- Does the outcome support, contradict, or leave the hypothesis unresolved?
  Evolution had lower observed mean candidate validation loss, but the paired
  interval includes zero; advantage is unresolved at this budget.
- Deviations from the approved protocol: none in the clean reportable run.
- Possible leakage, confounds, or validity threats: only three outer seeds and 40
  of 2,025 candidates per run; candidate early stopping makes epoch totals unequal;
  low-fidelity rankings may not match full retraining; one small transductive graph.
- Unexpected behavior and unsuccessful attempts: the invalid concurrent attempt is
  fully documented in INC-20261206-001. Exclusive locking prevented recurrence.
- Decision: retain the clean run.
- Follow-up action / decision-log update: group review Phase 4, commit/freeze the
  implementation, and approve Phase 5 graph representations/budgets.

### TEST-20261206-001 — Locked Phase 4 selected-architecture evaluation

- Selection experiment IDs: EXP-20261206-002.
- Evidence that selection/configuration was frozen before test access: all six
  searches completed and their winners/config checksum were written to
  `pretest_selection.json` before any final retrain accessed the test mask. File
  SHA-256: `3fda50cc2f319925c1a121c2774f44cdd8adf70b2afc94ff4f41989770913b0e`.
- Selected candidate/configuration checksum: six exact encodings/specifications are
  stored in the pre-test file; source config SHA-256 is
  `797c668726eca780d036858c29893582a54fbce482ba0e38a690171d3d58821c`.
- Retraining-from-scratch protocol and seeds: each method/outer-seed winner retrained
  independently with seeds `501`, `502`, and `503`, at most 200 epochs/patience 50.
- Dataset/split/test-mask ID: checksum-validated Planetoid Cora public split;
  1,000-node test mask.
- Number of test evaluations performed: 18, exactly one per final retrain.
- Predictive metrics with uncertainty: evolution test accuracy 0.7966 ± 0.0155 and
  macro-F1 0.7856 ± 0.0153; random accuracy 0.7997 ± 0.0102 and macro-F1 0.7897 ±
  0.0108. Paired evolution-minus-random accuracy difference −0.0031, 95% t interval
  [−0.0563, 0.0501]; no reliable predictive advantage is supported.
- Robustness metrics with uncertainty: not part of Phase 4.
- Inference/deployment metrics: evolution winners averaged 95,548 ± 2,199 parameters;
  random winners averaged 129,932 ± 53,964. Cost was not fitness, so this is
  incidental. Inference latency and directed messages are stored per retrain.
- Search cost: 11,443 candidate epochs, 700.14 seconds candidate training, and
  714.25 seconds summed search-run wall time.
- Final-training cost: 1,688 epochs and 125.68 seconds summed training wall time;
  total experiment wall time 1,113.70 seconds (18.56 minutes).
- Limitations and deviations: primary uncertainty uses three outer-seed means after
  averaging three retrains; intervals are wide. No graph optimization, resource
  objective, robustness, or external baseline claim is made.
- Result artifact path and checksum: same clean artifact and checksums as
  EXP-20261206-002.

### EST-20261206-003 — Matched Phase 5 graph-representation search

- Date and owner: 2026-12-06; `tsigemariam`, with repository-agent orchestration.
- Phase/RQ: Phase 5; graph-only representation study supporting later RQ1.
- Planned command: `env -u PYTHONPATH .venv/bin/run-cora-graph-search --config configs/search/cora_graph_search.yaml`.
- Candidate count: 2 representations × 2 methods × 3 outer seeds × 40 unique
  candidates = 480 candidate fits.
- Maximum candidate work: 28,800 epochs; early stopping is expected to reduce it.
- Final work: 12 frozen winners × 3 retraining seeds = 36 fits, at most 7,200
  epochs, with one locked test evaluation per fit.
- Expected wall time: approximately 30–50 minutes on the measured one-thread CPU,
  extrapolating conservatively from Phase 4 and allowing compact preprocessing and
  larger direct-mask artifacts.
- Expected memory and storage: approximately 550 MiB peak RSS and 50–100 MiB of
  ignored result artifacts; no GPU memory.
- Primary budget and stop rule: exactly 40 unique candidates per
  representation/method/seed; no test access during search.
- Approval: protocol implementation approved by the user on 2026-12-06; the user
  explicitly approved the full Phase 5 run after smoke verification on 2026-12-06.

### EXP-20261206-003 — Phase 5 graph-search smoke verification

- Date/time: 2026-12-06 12:33 Africa/Nairobi (UTC+03:00).
- Purpose: verify both representations, both search methods, model training,
  graph decoding, result writing, and pre-test freezing without accessing test
  metrics or spending the full approved budget.
- Command: `env -u PYTHONPATH .venv/bin/python -m joint_gnn_search.experiments.cora_graph_search --config configs/search/cora_graph_search.yaml --smoke`.
- Configuration: one outer seed (`601`), eight unique candidates per
  representation/method, population four, one elite, two training epochs.
- Artifact: `results/graph_search/cora_graph_representation_search_smoke_20261206T093315Z`;
  schema `phase5-v1`; size approximately 5.4 MiB.
- Outcome: four search runs completed; 32/32 unique candidate evaluations, zero
  failures, zero candidate test evaluations, and zero final test evaluations.
- Best realized retention ratios in execution order (direct evolution, direct
  random, compact evolution, compact random): 0.4066, 0.6838, 0.7639, 0.6790.
- Interpretation: the implementation path is operational. Smoke fitness values
  are not scientific results because candidates trained for only two epochs.
- Follow-up: obtain approval for EST-20261206-003 before the full reportable run.

### EXP-20261206-004 — Matched Phase 5 graph-representation search

#### Identity and reproducibility

- Date/time: 2026-12-06 12:30:46–12:42:08 Africa/Nairobi (UTC+03:00).
- Purpose: compare evolution and matched random search within direct and compact
  graph representations while keeping the Phase 1 GCN fixed.
- Related decisions: D-003 through D-007, D-009, D-013.
- Estimate and approval: EST-20261206-003; explicitly approved by the user.
- Command: `env -u PYTHONPATH .venv/bin/run-cora-graph-search --config configs/search/cora_graph_search.yaml`.
- Base Git commit and dirty state: `05473550ae7f15b5cd413a4f82e846896176055d`;
  the manifest records all uncommitted Phase 5 paths. The base commit alone cannot
  reconstruct this experiment.
- Artifact: `results/graph_search/cora_graph_representation_search_20261206T093046Z`;
  schema `phase5-v1`; 51 files; approximately 100 MiB.
- Source config SHA-256:
  `c354d53954b9d3f223eb58ee098570482b041a911b822881e38ebc05b343b5b0`.
- Resolved config SHA-256:
  `2af90a1607458c5a14f7f505c271b9ec02b41c2b519d9e1557b97ab809f10126`.
- Manifest SHA-256:
  `55a1dba964a87a7004fe479cb08a9c0dfea2603c3bdc0378f6553bdce6013833`.
- Artifact-set SHA-256, excluding the run lock:
  `e7f43d90e708ef1090c9127176b6271782c4ea34082386eebda03ebe6e498951`.

#### Protocol and audit

- Dataset/split: checksum-validated PyG Planetoid Cora public split; 140 train,
  500 validation, and 1,000 locked test nodes.
- Search seeds: 601, 602, and 603 for both methods and representations.
- Budget: exactly 40 unique candidates × two methods × two representations ×
  three seeds = 480/480 completed candidates.
- Candidate fidelity and fitness: 60 epochs/patience 15; minimum validation loss
  only. All candidates reached 60 epochs, totaling the maximum 28,800 epochs.
- Information boundary: full observed topology and all-node normalized features
  were used only for declared label-free graph construction. Training labels fit
  weights, validation labels selected candidates, and search received no test
  labels or metrics.
- Failures and duplicates: zero candidate failures; every run contained 40 unique
  encodings. No duplicate proposal occurred. Compact evolution recorded 194 total
  deterministic repair operations; direct genes require no value repair.
- Frozen selection: 12 winners were written before final evaluation; pre-test
  SHA-256 `3e9ce0221d3de78f3945fc7fff13b835b48f3fe6e93e746492da6727555d4bd9`.

#### Search outcomes

- Direct evolution: best validation loss 1.2934 ± 0.0107 and retained-edge ratio
  0.7563 ± 0.0862.
- Direct random: best validation loss 1.3025 ± 0.0045 and retained-edge ratio
  0.7511 ± 0.0824.
- Paired direct evolution-minus-random validation-loss difference: −0.0090,
  95% t interval [−0.0411, 0.0231].
- Compact evolution: best validation loss 1.3078 ± 0.0041 and retained-edge ratio
  0.7633 ± 0.1512.
- Compact random: best validation loss 1.3096 ± 0.0104 and retained-edge ratio
  0.7650 ± 0.0600.
- Paired compact evolution-minus-random validation-loss difference: −0.0018,
  95% t interval [−0.0352, 0.0317].
- Interpretation: evolution had lower observed mean search fitness in both
  representations, but neither paired interval excludes zero.

#### Cost and limitations

- Candidate-training time: 310.44 seconds; summed search-run wall time 336.80
  seconds. End-to-end experiment time was 682.57 seconds (11.38 minutes).
- Peak RSS: 584,128 KiB (approximately 570 MiB); CPU only.
- Deviations: none. Runtime was below estimate; artifact size reached the upper
  estimate because direct masks are stored for auditability.
- Limitations: three outer seeds, 40 samples from enormous direct/compact spaces,
  low-fidelity candidate training, validation-loss-only fitness, unequal encoding
  dimensionality/expressivity, one small transductive graph, and no connectivity
  repair. Results do not establish novelty or scalability.

### TEST-20261206-002 — Locked Phase 5 selected-graph evaluation

- Selection experiment: EXP-20261206-004.
- Frozen evidence: all 12 winners were recorded before test access; pre-test
  SHA-256 `3e9ce0221d3de78f3945fc7fff13b835b48f3fe6e93e746492da6727555d4bd9`.
- Retraining: each winner trained from scratch with seeds 701, 702, and 703 for
  200 epochs/patience 50; all reached 200 epochs.
- Test accesses: 36, exactly one per final retrain; 0 during search.
- Direct evolution: accuracy 0.7954 ± 0.0124, macro-F1 0.7857 ± 0.0113,
  retained-edge ratio 0.7563 ± 0.0862.
- Direct random: accuracy 0.7871 ± 0.0146, macro-F1 0.7756 ± 0.0133,
  retained-edge ratio 0.7511 ± 0.0824.
- Paired direct evolution-minus-random differences: accuracy +0.0083, 95% t
  interval [−0.0543, 0.0710]; macro-F1 +0.0101, interval [−0.0455, 0.0657].
- Compact evolution: accuracy 0.7708 ± 0.0175, macro-F1 0.7571 ± 0.0192,
  retained-edge ratio 0.7633 ± 0.1512.
- Compact random: accuracy 0.7714 ± 0.0047, macro-F1 0.7617 ± 0.0050,
  retained-edge ratio 0.7650 ± 0.0600.
- Paired compact evolution-minus-random differences: accuracy −0.0007, 95% t
  interval [−0.0338, 0.0325]; macro-F1 −0.0046, interval [−0.0404, 0.0313].
- Final cost: 7,200 epochs and 83.87 seconds summed training time.
- Conclusion: direct-mask GA has a positive observed mean predictive difference,
  but uncertainty is wide and includes zero. Compact GA shows no observed
  advantage. Phase 5 therefore does not establish a reliable GA advantage.

### EST-20261206-004 — Matched Phase 6 joint search and ablations

- Date and owner: 2026-12-06; `tsigemariam`, with repository-agent orchestration.
- Phase/RQ: Phase 6; RQ1 joint versus graph-only, architecture-only, sequential,
  and random controls.
- Planned command: `env -u PYTHONPATH .venv/bin/run-cora-joint-search --config configs/search/cora_joint_search.yaml`.
- Candidate count: five conditions × three outer seeds × 40 unique candidates =
  600 candidate fits.
- Maximum candidate work: 36,000 epochs; early stopping may reduce it.
- Final work: 15 frozen winners × three retraining seeds = 45 fits, at most 9,000
  epochs, with one locked test evaluation per fit.
- Expected wall time: approximately 30–60 minutes on one CPU thread, using Phase 4
  architecture and Phase 5 graph-search measurements as bounds.
- Expected memory/storage: approximately 600 MiB peak RSS and 120–180 MiB ignored
  artifacts; no GPU memory.
- Primary budget and stop rule: exactly 40 unique candidates per condition/seed;
  sequential uses 20 graph plus 20 architecture candidates; no test access during
  search.
- Approval status: Phase 6 implementation protocol approved by the user's
  instruction to progress; the user explicitly approved the full Phase 6 run
  after smoke verification on 2026-12-06.

### EXP-20261206-005 — Phase 6 joint-search smoke verification

- Date/time: 2026-12-06 12:54 Africa/Nairobi (UTC+03:00).
- Purpose: exercise joint evolution, joint random, graph-only,
  architecture-only, and sequential execution on Cora without test access.
- Command: `env -u PYTHONPATH .venv/bin/run-cora-joint-search --config configs/search/cora_joint_search.yaml --smoke`.
- Smoke protocol: outer seed 801; eight unique candidates per condition; two
  training epochs; population four/one elite; sequential split four plus four.
- Artifact: `results/joint_search/cora_joint_graph_architecture_search_smoke_20261206T095433Z`;
  schema `phase6-v1`; approximately 7.4 MiB.
- Outcome: 40/40 candidates completed, zero failures, zero candidate or final test
  evaluations, and all five winners froze in the pre-test artifact.
- Invariant audit: eight unique encodings per condition; all graphs symmetric;
  graph-only used one fixed architecture; architecture-only used one full graph;
  sequential stage two used one frozen stage-one graph and exact 4+4 staging.
- Interpretation: implementation path is operational. Two-epoch smoke fitness is
  not scientific evidence.
- Follow-up: obtain approval for EST-20261206-004 before the full reportable run.

### EXP-20261206-006 — Matched Phase 6 joint search and ablations

#### Identity and reproducibility

- Date/time: 2026-12-06 12:52:45–13:14:03 Africa/Nairobi (UTC+03:00).
- Purpose: evaluate RQ1 by comparing joint evolution with joint random,
  graph-only, architecture-only, and sequential controls under equal candidate
  counts and candidate-training fidelity.
- Related decisions: D-001 through D-007, D-009, D-011, D-013, D-014.
- Estimate/approval: EST-20261206-004; explicitly approved by the user.
- Command: `env -u PYTHONPATH .venv/bin/run-cora-joint-search --config configs/search/cora_joint_search.yaml`.
- Base Git commit and dirty state: `8999076baa1597afac899b44eabad86498aea16c`;
  the manifest records all uncommitted Phase 6 paths. The base commit alone cannot
  reconstruct the run.
- Artifact: `results/joint_search/cora_joint_graph_architecture_search_20261206T095245Z`;
  schema `phase6-v1`; 63 files; approximately 127 MiB.
- Source config SHA-256:
  `3859ea60715701e15824d6db8e7f37c141796bfdaa83a59554d83a8b4a84c261`.
- Resolved config SHA-256:
  `d7cb4d635715fda33c298b92de31637cd90063d004e748161b23b3d5a7af9890`.
- Manifest SHA-256:
  `47588fa655d3d05add5da333ea9a14d1afb36381bb1cdde6b66f1a90a5864040`.
- Artifact-set SHA-256, excluding the run lock:
  `d1efef1266df1fe197d2ba8b5720036abeda116829d6e19b8023e2db93a23191`.

#### Protocol and audit

- Dataset/split: checksum-validated Planetoid Cora public split; 140 train, 500
  validation, and 1,000 locked test nodes.
- Search/final seeds: outer 801–803; final retraining 901–903.
- Budget: five conditions × three seeds × 40 unique candidates = 600/600.
- Sequential allocation: exactly 20 graph-stage and 20 architecture-stage fits in
  every seed; stage two used the single frozen stage-one graph.
- Information boundary: training labels fit weights, validation loss selected
  candidates, and no search evaluation accessed test labels or metrics.
- Invariant audit: all graphs symmetric; all masks contained 5,278 pair genes;
  graph-only held the architecture fixed; architecture-only held the full graph
  fixed; all 40 candidates were unique per run; elites were preserved within
  every evolutionary stage.
- Failures/variation: zero candidate failures; 11 duplicate proposals, all in
  architecture-only evolution and rejected/cached; 143 architecture repair events.
- Frozen selection: 15 winners recorded before test access; SHA-256
  `a26771ad12de349479c14c7d0cc73f447169677cb0f28377ea3f06c737929777`.

#### Search outcomes

| Condition | Best validation loss | Retained-edge ratio | Selected parameters |
|---|---:|---:|---:|
| Joint evolution | 0.8004 ± 0.0491 | 0.6405 ± 0.0988 | 79,324 ± 26,933 |
| Joint random | 0.8220 ± 0.0522 | 0.6764 ± 0.0217 | 97,356 ± 2,778 |
| Graph-only evolution | 1.3149 ± 0.0194 | 0.6914 ± 0.0758 | 23,063 ± 0 |
| Architecture-only evolution | 0.6133 ± 0.0180 | 1.0000 ± 0 | 128,668 ± 55,019 |
| Sequential evolution | 0.8047 ± 0.0580 | 0.6953 ± 0.0786 | 104,097 ± 84,687 |

- Joint evolution minus joint random candidate validation loss: −0.0216, 95% t
  interval [−0.2172, 0.1740].
- Joint evolution minus architecture-only candidate validation loss: +0.1871,
  interval [0.0230, 0.3512]; architecture-only was better at selection fidelity.
- Candidate count was matched, but consumed epochs and per-epoch work differed as
  declared because early stopping, graph density, and operators differed.

#### Cost and limitations

- Candidate epochs: 29,823; candidate-training time 1,008.64 seconds; summed
  search-run wall time 1,044.45 seconds.
- Final epochs: 5,078; final-training time 200.38 seconds.
- End-to-end wall time: 1,277.90 seconds (21.30 minutes).
- Peak RSS: 564,624 KiB (approximately 551 MiB); CPU only.
- Deviations: none. Runtime and artifact size were within the approved estimate.
- Limitations: three outer seeds, 40 candidates from a huge joint space,
  low-fidelity ranking, validation-loss-only fitness, no resource penalty, one
  transductive graph, and direct masks that do not demonstrate scalability.

### TEST-20261206-003 — Locked Phase 6 joint-search evaluation

- Selection experiment: EXP-20261206-006.
- Frozen evidence: 15 winners recorded before test access; SHA-256
  `a26771ad12de349479c14c7d0cc73f447169677cb0f28377ea3f06c737929777`.
- Retraining/test access: each winner retrained from scratch with seeds 901–903;
  45 final records and exactly 45 locked test evaluations; zero during search.

| Condition | Test accuracy | Test macro-F1 | Retained edges | Parameters |
|---|---:|---:|---:|---:|
| Joint evolution | 0.7407 ± 0.0205 | 0.7273 ± 0.0236 | 0.6405 ± 0.0988 | 79,324 ± 26,933 |
| Joint random | 0.7486 ± 0.0402 | 0.7403 ± 0.0319 | 0.6764 ± 0.0217 | 97,356 ± 2,778 |
| Graph-only evolution | 0.7786 ± 0.0124 | 0.7683 ± 0.0129 | 0.6914 ± 0.0758 | 23,063 ± 0 |
| Architecture-only evolution | 0.7984 ± 0.0067 | 0.7902 ± 0.0075 | 1.0000 ± 0 | 128,668 ± 55,019 |
| Sequential evolution | 0.7513 ± 0.0360 | 0.7433 ± 0.0310 | 0.6953 ± 0.0786 | 104,097 ± 84,687 |

- Joint evolution minus joint random accuracy: −0.0079, 95% t interval
  [−0.1364, 0.1206]; macro-F1 −0.0130, interval [−0.1318, 0.1058].
- Joint evolution minus graph-only accuracy: −0.0379, interval
  [−0.1195, 0.0438]; macro-F1 −0.0411, interval [−0.1315, 0.0494].
- Joint evolution minus architecture-only accuracy: −0.0578, interval
  [−0.1015, −0.0140]; macro-F1 −0.0629, interval [−0.1188, −0.0069].
- Joint evolution minus sequential accuracy: −0.0107, interval
  [−0.1511, 0.1297]; macro-F1 −0.0160, interval [−0.1510, 0.1189].
- Interpretation: joint evolution produced the sparsest mean selected graphs but
  did not improve predictive performance. Architecture-only was reliably more
  accurate within this three-seed protocol. Joint random and sequential were also
  numerically above joint evolution, with wide intervals. The RQ1 hypothesis is
  not supported under D-014; this is a valid negative result, not a failed run.
