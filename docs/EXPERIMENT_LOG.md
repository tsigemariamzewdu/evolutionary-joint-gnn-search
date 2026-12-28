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
| EXP-20261206-007 | 2026-12-06 | 7 | P4 foundation | Pareto/topology-aware smoke check | Completed | `configs/search/cora_resource_aware_search.yaml` | `f3748db` + Phase 7 dirty state | `results/resource_aware_search/cora_resource_aware_joint_search_smoke_20261206T103847Z` | 32/32 search candidates and 8/8 fidelity fits; no test access |
| EXP-20261206-008 | 2026-12-06 | 7 | P4 / RQ1 development | Topology-aware Pareto evolution vs random | Completed | `configs/search/cora_resource_aware_search.yaml` | `f3748db` + recorded Phase 7 dirty state | `results/resource_aware_search/cora_resource_aware_joint_search_20261206T104506Z` | 720/720 candidates; 24/24 fidelity fits; zero search test access |
| TEST-20261206-004 | 2026-12-06 | 7 | P4 / RQ1 development | Locked Pareto-compromise evaluation | Completed | Pre-test SHA-256 `d46b4d21...` | Same as EXP-20261206-008 | Same artifact | Wide evolution 0.7541 vs random 0.7446 accuracy; interval includes zero |
| EXP-20261206-009 | 2026-12-06 | 7 confirmation | P4 / RQ1 | Frozen Phase 7 CiteSeer smoke check | Completed | `configs/search/citeseer_resource_aware_confirmation.yaml` | `f3748db` + recorded Phase 7/confirmation dirty state | `results/resource_aware_confirmation/citeseer_resource_aware_joint_confirmation_smoke_20261206T140131Z` | 32/32 search candidates and 8/8 fidelity fits; no test access |
| EXP-20261207-001 | 2026-12-06–07 | 7 confirmation | P4 / RQ1 | Frozen Phase 7 CiteSeer search and fidelity study | Completed | `configs/search/citeseer_resource_aware_confirmation.yaml` | `f3748db` + recorded Phase 7/confirmation dirty state | `results/resource_aware_confirmation/citeseer_resource_aware_joint_confirmation_20261206T140343Z` | 2,400/2,400 candidates; primary hypervolume advantage not established |
| TEST-20261207-001 | 2026-12-07 | 7 confirmation | RQ1 | Locked CiteSeer compromise evaluation | Completed | Pre-test SHA-256 `40523207...` | Same as EXP-20261207-001 | Same artifact | Wide evolution +0.0451 accuracy and −0.2566 normalized messages vs random; paired intervals exclude zero |
| EXP-20261207-002 | 2026-12-07 | 8 foundation | RQ1 context | Ten-seed full-graph CiteSeer GCN | Completed | `configs/baseline/citeseer_gcn_contextual.yaml` | `f3748db` + recorded dirty state | `results/baseline_confirmation/citeseer_gcn_contextual_baseline_20261207T081555Z` | 10/10 runs; test accuracy 0.7068 ± 0.0058 |
| TEST-20261207-002 | 2026-12-07 | 8 foundation | RQ1 context | Locked full-graph CiteSeer GCN evaluation | Completed | Resolved config SHA-256 `2ddb1bcf...` | Same as EXP-20261207-002 | Same artifact | GCN outperformed wide evolution predictively; evolution retained fewer edges/messages |
| EXP-20261207-003 | 2026-12-07 | 9 feasibility | RQ1 context | One-seed frozen Phase 7 transfer to PubMed | Completed | `configs/search/pubmed_resource_aware_feasibility.yaml` | `f3748db` + recorded dirty state | `results/resource_aware_feasibility/pubmed_resource_aware_feasibility_20261207T085122Z` | 240/240 candidates; random higher hypervolume in both constraints |
| EXP-20261207-004 | 2026-12-07 | 8–9 context | RQ1 context | Ten-seed full-graph PubMed GCN | Completed | `configs/baseline/pubmed_gcn_contextual.yaml` | `f3748db` + recorded dirty state | `results/baseline_confirmation/pubmed_gcn_contextual_baseline_20261207T084935Z` | 10/10 runs; test accuracy 0.7915 +/- 0.0044 |
| TEST-20261207-003 | 2026-12-07 | 8–9 context | RQ1 context | Locked full-graph PubMed GCN evaluation | Completed | Resolved config SHA-256 `073f8722...` | Same as EXP-20261207-004 | Same artifact | Macro-F1 0.7883 +/- 0.0034; test used exactly once per seed |
| AUDIT-20261207-001 | 2026-12-07 | 8 | RQ2 feasibility | GASSIP/EGNAS provenance, protocol, and compatibility audit | Completed | D-019 audit rules | EGNAS `3a879036...`; local docs at recorded dirty state | `docs/BASELINE_REPRODUCTION_AUDIT.md` | GASSIP unavailable; EGNAS partial setup only; neither reproduced |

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

### EST-20261206-005 — Phase 7 topology-aware Pareto search

- Date and owner: 2026-12-06; `tsigemariam`, with repository-agent orchestration.
- Phase/property: Phase 7; resource-aware P4 and revised joint-search development.
- Planned command: `env -u PYTHONPATH .venv/bin/run-cora-resource-aware-search --config configs/search/cora_resource_aware_search.yaml`.
- Search work: two methods × two retention constraints × three seeds × 60 unique
  candidates = 720 candidate fits, at most 57,600 epochs.
- Fidelity work: 12 candidates at 30 and 120 epochs = 24 fits and 1,800 maximum
  epochs, with identical initialization within each pair.
- Final work: 12 frozen compromises × three seeds = 36 fits, at most 7,200 epochs,
  with one locked test evaluation per fit.
- Expected wall time: approximately 45–90 minutes on one CPU thread, including
  topology-aware variation, Pareto bookkeeping, fidelity analysis, and final fits.
- Expected memory/storage: approximately 650 MiB peak RSS and 180–260 MiB ignored
  artifacts; no GPU memory.
- Hard stopping rule: exact candidate counts; retention constraints enforced by
  deterministic repair; no test access during search or fidelity analysis.
- Approval status: implementation protocol approved by the user's instruction to
  try the preregistered redesign; the user explicitly instructed execution of
  Phase 7 after smoke verification on 2026-12-06.

### EXP-20261206-007 — Phase 7 Pareto-search smoke verification

- Date/time: 2026-12-06 13:38 Africa/Nairobi (UTC+03:00).
- Purpose: exercise both retention constraints, both Pareto methods, topology
  repair/variation, hypervolume, compromise freezing, and paired fidelity analysis
  without test access.
- Command: `env -u PYTHONPATH .venv/bin/run-cora-resource-aware-search --config configs/search/cora_resource_aware_search.yaml --smoke`.
- Smoke protocol: seed 1001; eight unique candidates per method/constraint; two
  candidate epochs; population four; four fidelity candidates at one/two epochs.
- Artifact: `results/resource_aware_search/cora_resource_aware_joint_search_smoke_20261206T103847Z`;
  schema `phase7-v1`; approximately 6.5 MiB.
- Outcome: 32/32 search candidates and 8/8 fidelity fits completed; zero failures,
  zero candidate/fidelity/final test evaluations, and four compromises froze.
- Invariant audit: eight unique candidates per run; all high candidates retained
  70–95%, all wide candidates retained 50–95%, every decoded graph had zero
  isolated nodes, Pareto front sizes were 2–4, and all hypervolumes were finite and
  positive. Low/high fidelity pairs used identical model seeds.
- Smoke rank diagnostic: Spearman rho 0.80 over four two-epoch-scale samples; not
  a scientific result because both the sample and fidelities are smoke-reduced.
- Follow-up: obtain approval for EST-20261206-005 before the full reportable run.

### EXP-20261206-008 — Phase 7 topology-aware Pareto search

#### Identity and reproducibility

- Date/time: 2026-12-06 13:45:06–14:36:13 Africa/Nairobi (UTC+03:00).
- Purpose: evaluate a preregistered topology/resource-aware method revision on
  Cora development data without erasing or rerunning Phase 6 for favorable seeds.
- Related decision: D-015; phase/property: Phase 7 and P4.
- Estimate/approval: EST-20261206-005; explicitly instructed by the user.
- Command: `env -u PYTHONPATH .venv/bin/run-cora-resource-aware-search --config configs/search/cora_resource_aware_search.yaml`.
- Base Git commit and dirty state: `f3748db355d8cf0fc1d7abea121bc7b1aa1ff313`;
  manifest records all uncommitted Phase 7 paths.
- Artifact: `results/resource_aware_search/cora_resource_aware_joint_search_20261206T104506Z`;
  schema `phase7-v1`; 52 files; approximately 156 MiB.
- Source config SHA-256:
  `fb8cc1e6c7eec08891e958f8ffa0e480b7c75b8b2a853781a2dcfe19df6e503e`.
- Resolved config SHA-256:
  `da24f051a3c19c2ba6f490311600db91e96b60a2456cb7f43aa2e834502cae10`.
- Manifest SHA-256:
  `4d8cb825b815bd69e7d3aca1074a863d3566ffa7697340f0fc91d78100d5af63`.
- Artifact-set SHA-256, excluding the run lock:
  `2b1a9cd694be5e1a9fe8056e2102726da57c5bb0940867822dbace2ff6a860b4`.

#### Protocol and audit

- Search: 720/720 unique candidates; two methods × two retention constraints ×
  three outer seeds × 60 candidates. Zero failures and zero search test accesses.
- Fidelity diagnostic: 12 candidates × low/high fidelity = 24/24 fits, identical
  initialization within pairs, and zero test access.
- Constraints/invariants: all masks stayed within 70–95% or 50–95% as declared;
  every candidate and final graph had zero isolated nodes and symmetric pairs.
- Resource objective: directed messages normalized by the full-graph Phase 1 GCN
  entered Pareto selection; resource awareness is implemented rather than merely
  reported after selection.
- Pareto/selection audit: every compromise belonged to its final nondominated
  archive; 12 compromises froze before test access; pre-test SHA-256
  `d46b4d21bf6094115758b6e913a7c66b1fa0ae49e6c9fcf8e810d24a82291ee5`.
- Variation audit: 61,001 recorded deterministic graph/architecture repair
  operations and zero duplicate proposals. High repair counts primarily reflect
  minimum-degree restoration in independently sampled random graphs and are
  retained as method cost, not hidden.

#### Search outcomes

| Constraint/method | Hypervolume | Front size | Selected validation loss | Retained edges | Normalized messages |
|---|---:|---:|---:|---:|---:|
| High evolution | 3.8790 ± 0.2724 | 13.3 | 0.8119 | 0.7961 | 0.7357 |
| High random | 4.1886 ± 0.1430 | 9.7 | 0.7715 | 0.7815 | 1.0691 |
| Wide evolution | 5.6454 ± 0.6274 | 13.3 | 0.8838 | 0.6633 | 0.9086 |
| Wide random | 6.5014 ± 0.0704 | 11.7 | 0.8757 | 0.6180 | 0.9523 |

- High evolution-minus-random hypervolume: −0.3097, 95% t interval
  [−1.2989, 0.6796].
- Wide evolution-minus-random hypervolume: −0.8560, interval
  [−2.2402, 0.5282].
- Random search had higher observed mean hypervolume under both constraints, but
  three-seed intervals include zero. The primary Pareto-quality result therefore
  does not establish an evolutionary advantage.

#### Fidelity and cost

- Fidelity rank agreement: Spearman rho 0.5385, descriptive p=0.0709; two of the
  three high-fidelity top-quartile candidates also appeared in the low-fidelity
  top quartile. Rank preservation is moderate, not strong.
- Candidate epochs/training time: 42,140 epochs and 2,576.36 seconds.
- Summed search-run wall time: 2,736.92 seconds.
- Fidelity epochs/training time: 1,800 epochs and 92.90 seconds.
- Final epochs/training time: 4,294 epochs and 208.64 seconds.
- End-to-end wall time: 3,067.45 seconds (51.12 minutes).
- Peak RSS: 603,372 KiB (approximately 589 MiB); CPU only.
- Deviations: none. Runtime, memory, and artifact size were within estimate.

### TEST-20261206-004 — Locked Phase 7 compromise evaluation

- Selection experiment: EXP-20261206-008.
- Frozen evidence: 12 selected compromises recorded before test access; SHA-256
  `d46b4d21bf6094115758b6e913a7c66b1fa0ae49e6c9fcf8e810d24a82291ee5`.
- Retraining/test access: 36 final records, exactly one locked test evaluation per
  record, and zero during search/fidelity analysis.

| Constraint/method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | 0.7611 ± 0.0462 | 0.7516 ± 0.0448 | 0.7961 | 0.7357 | 77,004 |
| High random | 0.7696 ± 0.0195 | 0.7605 ± 0.0163 | 0.7815 | 1.0691 | 129,996 |
| Wide evolution | 0.7541 ± 0.0154 | 0.7437 ± 0.0152 | 0.6633 | 0.9086 | 78,864 |
| Wide random | 0.7446 ± 0.0203 | 0.7397 ± 0.0270 | 0.6180 | 0.9523 | 145,740 |

- High evolution-minus-random accuracy: −0.0084, 95% t interval
  [−0.1629, 0.1460]; message-cost difference −0.3334, interval
  [−0.6782, 0.0114].
- Wide evolution-minus-random accuracy: +0.0096, interval [−0.0095, 0.0286];
  message-cost difference −0.0436, interval [−0.4409, 0.3537]; retained-edge
  difference +0.0453, interval [−0.1129, 0.2036].
- Interpretation: wide evolution has a promising positive mean accuracy difference
  plus lower mean message and parameter costs, but retains more edges and has lower
  mean search hypervolume. All paired intervals include zero. Phase 7 establishes
  resource-aware capability P4 but does not establish GA superiority. Because Cora
  is development data after prior test inspection, even a stronger difference
  would require unchanged confirmation on untouched datasets.

### EST-20261206-006 — Frozen Phase 7 CiteSeer confirmation

- Related decision IDs / phase / RQ: D-015 and D-016; Phase 7 confirmation; P4
  and RQ1.
- Purpose and stopping rule: transfer the frozen Phase 7 method unchanged to the
  previously unevaluated CiteSeer public split. Every search stops at exactly 60
  unique candidates; early stopping may reduce epochs but not candidate counts.
- Methods and conditions: Pareto evolution and matched Pareto random sampling
  under both frozen high and wide retention constraints.
- Dataset / split: checksum-validated PyG Planetoid CiteSeer public split; 120
  train, 500 validation, 1,000 locked test, and 1,707 unassigned nodes. No
  CiteSeer predictive or test metric was inspected before the protocol freeze.
- Independent search seeds: ten paired outer seeds, 2001–2010.
- Candidates per run: 60; 40 runs; 2,400 candidate evaluations total.
- Training work: at most 192,000 candidate epochs; 24 fidelity fits totaling
  1,800 fixed epochs; 40 compromises × three final seeds × at most 200 epochs =
  24,000 final epochs; 217,800 maximum epochs across the separated stages.
- Estimated wall time: approximately 6–9 CPU hours on the recorded one-thread
  host. The CiteSeer smoke used the same 76 reduced epochs as the Cora smoke and
  took 10.12 versus 4.25 summed training seconds (2.38×). Applying that ratio and
  the 10/3 seed expansion to the 51.1-minute Cora run gives about 6.8 hours;
  early-stopping differences justify the wider range. This calibration does not
  alter the method or hard budget.
- Estimated peak memory and storage: 0.9–1.1 GiB RAM, no GPU/VRAM, and
  approximately 450–700 MiB of result artifacts plus the 49 MiB local dataset.
- Primary hard budget: candidate evaluations, enforced inside each search and
  audited in the manifest. Search, fidelity, final retraining, and inference
  costs are recorded separately.
- Approval: the user explicitly requested the unchanged CiteSeer confirmation
  with at least five and preferably ten seeds on 2026-12-06; D-016 fixes ten.

### EXP-20261206-009 — Frozen Phase 7 CiteSeer smoke check

- Date/time: 2026-12-06 17:01:31–17:01:52 Africa/Nairobi (UTC+03:00).
- Purpose: validate the dataset-only transfer, hard budgets, graph invariants,
  and no-test boundary before the full ten-seed confirmation.
- Related decisions/estimate: D-015, D-016, and EST-20261206-006.
- Command: `env -u PYTHONPATH .venv/bin/run-citeseer-resource-aware-confirmation
  --config configs/search/citeseer_resource_aware_confirmation.yaml --smoke`.
- Artifact: `results/resource_aware_confirmation/citeseer_resource_aware_joint_confirmation_smoke_20261206T140131Z`;
  schema `phase7-v1`; 5.7 MiB; artifact-set SHA-256
  `f36a8de8d3a7827baf1b2065e780f78497074a7a4bbbf40723bf7732cd8b58c3`.
- Manifest SHA-256:
  `8f7ca39c5d0c3ffcfd77644cbf69bc4ef16dd5fdf2c4a0743efe0d1662a98eae`;
  pre-test selection SHA-256:
  `390c94313900eaeccb96431b75e41dfcbd7a8719cd9be3fa2b562d1700c0248d`.
- Dataset audit: checksum-validated CiteSeer public split, 3,327 nodes, 3,703
  features, six classes, 4,552 canonical undirected edges, and expected split
  counts. The full graph has 48 originally isolated nodes.
- Outcome: all 32 reduced search candidates completed and were unique; all eight
  fidelity fits completed; final retrains and test evaluations were zero. Every
  high candidate stayed in `[0.70, 0.95]`, every wide candidate stayed in
  `[0.50, 0.95]`, and every candidate retained exactly the original 48 isolated
  nodes without creating additional isolates. Pareto fronts and hypervolumes were
  finite for all four runs.
- Cost: 18.29 seconds recorded experiment wall time (20.91 seconds external),
  10.12 summed training seconds, 888,216 KiB peak RSS, and CPU only. The 0.4
  smoke Spearman correlation and zero top-quartile overlap are not scientific
  outcomes because smoke reduced the sample and fidelities.
- Freeze audit: all four Phase 7 method/config checksums still match D-016. No
  method change or test-result inspection followed the smoke run.

### EXP-20261207-001 — Frozen Phase 7 CiteSeer confirmation search

#### Identity and audit

- Date/time: 2026-12-06 17:03:43 to 2026-12-07 10:15:05 Africa/Nairobi.
- Decisions/estimate: D-015, D-016, and EST-20261206-006; explicitly approved by
  the user's instruction to run unchanged confirmation with preferably ten seeds.
- Command: `env -u PYTHONPATH .venv/bin/run-citeseer-resource-aware-confirmation
  --config configs/search/citeseer_resource_aware_confirmation.yaml`.
- Artifact: `results/resource_aware_confirmation/citeseer_resource_aware_joint_confirmation_20261206T140343Z`;
  schema `phase7-v1`; 165 files; approximately 457 MiB.
- Search/fidelity: 2,400/2,400 candidate fits and 24/24 fidelity fits completed;
  zero failures, zero duplicate proposals, zero cache hits, and zero test accesses.
- Graph audit: every high candidate retained 0.7808–0.9499 and every wide
  candidate 0.6637–0.9499; every graph retained the 48 original CiteSeer
  isolates without creating new ones. There were 414,007 recorded deterministic
  repair actions.
- Frozen method hashes remained `fb8cc1e...`, `bc2ebd04...`, `3692038a...`, and
  `853e0dcf...`, exactly matching D-016.
- Pre-test freeze: all 40 compromises were recorded before test access under
  SHA-256 `4052320748aa6ebf21c92b762e667b074c3174d76bdf9d5dfb1512859e57c96c`.

#### Primary search result

- High evolution hypervolume 2.8975 ± 0.1163 versus random 2.8479 ± 0.0536;
  paired difference +0.0497, 95% interval [−0.0405, +0.1398], 8/10 wins.
- Wide evolution hypervolume 4.3967 ± 0.2137 versus random 4.4574 ± 0.1234;
  paired difference −0.0607, interval [−0.2168, +0.0953], 3/10 wins.
- Conclusion: the preregistered primary hypervolume comparison does not establish
  an evolutionary advantage under either frozen constraint.
- Fidelity: Spearman ρ 0.7692, descriptive p 0.00345, with 1/3 top-quartile
  overlap. Ranking fidelity is moderate-to-strong overall but imperfect at the top.

#### Cost

- Search: 134,409 epochs, 19,108.38 summed training seconds, and 19,730.50 summed
  per-run wall seconds. Fidelity: 1,800 epochs and 254.24 training seconds.
- Final retraining (reported separately): 18,789 epochs and 3,394.71 seconds.
- Recorded end-to-end wall time: 61,882.74 seconds (17 h 11 m); external process
  CPU utilization averaged 38% because of descheduling/interrupted monitoring.
  Peak RSS was 888,212 KiB (about 867 MiB), CPU only.
- Deviation: wall time exceeded the 6–9 hour estimate, while 6.32 hours of summed
  model-training work matched it. Budgets, fidelities, seeds, and method did not
  deviate.
- Manifest SHA-256:
  `11c393a38d9bff8b79f3c97f5abea9e64dc270f2dac72582de8c40abbdf10a6b`;
  artifact-set SHA-256 excluding the lock:
  `b69b9a43293d1b5054dcbd148fdc1a054bde10651ae7fe6c654388b377c3aa62`.

### TEST-20261207-001 — Locked CiteSeer compromise evaluation

- Selection experiment: EXP-20261207-001.
- Frozen evidence: 40 compromises and pre-test SHA-256 `4052320748...e57c96c`.
- Evaluation: three from-scratch retrains per compromise using seeds 2101–2103;
  120 records and exactly 120 locked test evaluations; zero failures.

| Constraint/method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | 0.6838 ± 0.0281 | 0.6551 ± 0.0253 | 0.8099 | 0.7723 | 279,728 |
| High random | 0.6620 ± 0.0364 | 0.6308 ± 0.0331 | 0.8146 | 1.0773 | 157,031 |
| Wide evolution | 0.6885 ± 0.0162 | 0.6571 ± 0.0173 | 0.7092 | 0.6927 | 284,890 |
| Wide random | 0.6435 ± 0.0467 | 0.6151 ± 0.0430 | 0.7106 | 0.9493 | 179,270 |

- High evolution-minus-random accuracy +0.0219, paired 95% interval
  [−0.0159, +0.0596]; Macro-F1 +0.0243 [−0.0108, +0.0595]; normalized messages
  −0.3050 [−0.4668, −0.1433]. Predictive intervals cross zero, while message
  cost is reliably lower.
- Wide evolution-minus-random accuracy +0.0451, interval [+0.0137, +0.0764];
  Macro-F1 +0.0420 [+0.0131, +0.0709]; normalized messages −0.2566
  [−0.4385, −0.0748]; retained-edge difference −0.0014
  [−0.0401, +0.0373].
- High evolution-minus-random measured inference latency was +59.42 ms, interval
  [+0.27, +118.57]; wide latency was +16.17 ms [−52.85, +85.19]. Lower message
  proxy therefore did not establish lower measured latency.
- Interpretation: the frozen wide condition supports a positive predictive and
  message-cost trade-off across ten paired outer seeds. It does not overturn the
  negative/inconclusive primary hypervolume result, establish parameter or
  runtime efficiency, prove scalability, or justify universal GA-superiority
  claims. See `docs/CITESEER_CONFIRMATION_RESULTS.md` for the complete boundary.

### EST-20261207-001 — Contextual full-graph CiteSeer GCN

- Related decision/phase/RQ: D-017; Phase 8 foundation; RQ1 context.
- Purpose: contextualize the D-016 evolution-versus-random result with an untuned
  standard GCN while preserving the completed confirmation.
- Protocol: checksum-validated CiteSeer public split; exact D-009 model/training
  protocol; ten new seeds 2301–2310; validation-loss checkpoint selection and one
  locked test evaluation per seed.
- Hard budget: ten runs × at most 200 epochs = at most 2,000 epochs; early stopping
  may reduce epochs but not the number of seeds.
- Estimated cost: approximately 2–5 CPU minutes based on the existing CiteSeer
  smoke/full-training measurements; under 1 GiB peak RAM and under 5 MiB results.
- Cost separation: this is neither search nor final training for D-016; its time,
  latency, and test accesses are reported as an independent contextual experiment.
- Approval: user instructed immediate progression on 2026-12-07 because the
  submission deadline is near.

### EXP-20261207-002 — Contextual full-graph CiteSeer GCN

- Date/time: 2026-12-07 11:15:55–11:16:48 Africa/Nairobi.
- Decision/estimate: D-017 and EST-20261207-001.
- Command: `env -u PYTHONPATH .venv/bin/run-citeseer-gcn-contextual --config
  configs/baseline/citeseer_gcn_contextual.yaml`.
- Smoke verification: one seed × two epochs completed with zero test evaluations
  at `results/baseline_confirmation/citeseer_gcn_contextual_baseline_smoke_20261207T081926Z`.
- Full artifact: `results/baseline_confirmation/citeseer_gcn_contextual_baseline_20261207T081555Z`;
  approximately 696 KiB; ten seeds and ten exactly-once locked test evaluations.
- Protocol: checksum-validated CiteSeer public split; full observed graph; exact
  D-009 two-layer 16-hidden GCN and training schedule; no test metrics used for
  training or checkpoint selection.
- Outcome: test accuracy 0.7068 ± 0.0058, Macro-F1 0.6758 ± 0.0065, validation
  accuracy 0.7004 ± 0.0109, 59,366 parameters, and 6.68 ± 0.28 ms inference.
  All ten runs completed 200 epochs; best epoch averaged 199.9.
- Cost: 2,000 epochs; 46.07 summed training seconds; 53.07 seconds external wall
  time; 439,496 KiB peak RSS; CPU only; zero failures.
- Checksums: source config `91b1d21b3370038e22f58cd5d02af5aaabb49973e83688ba2aa87dd1f7a3e080`;
  resolved config `2ddb1bcfd6747cdddd475ab123f307ea7b27b9efbdc92b8840018600b9ead99c`;
  manifest `0ddf30dd5023d521f2b13ed1cb52f735431e798b215680c4450a25dd9544af92`;
  artifact set `fa765a6de93dcf753df99c0ba3cb56feb26043ab8da38542cb3cdd8d1bbab560`.

### TEST-20261207-002 — Standard GCN context for wide evolution

- Compared units: ten independent wide-evolution outer-seed marginal values from
  TEST-20261207-001 and ten independent GCN model seeds from EXP-20261207-002.
  Welch intervals are used; this is not a paired or preregistered confirmation.
- Wide evolution minus GCN accuracy: −0.0183, 95% interval
  [−0.0302, −0.0063]; Macro-F1 −0.0187 [−0.0315, −0.0060].
- Evolution minus GCN retained-edge ratio: −0.2908
  [−0.3126, −0.2690]; normalized messages −0.3073
  [−0.4261, −0.1885].
- Evolution minus GCN parameters: +225,524 [125,967, 325,080]; measured
  inference latency +85.32 ms [40.05, 130.58].
- Interpretation: evolution's positive result is relative to matched random search.
  Against a standard GCN it trades approximately 1.83 accuracy points for about
  29% fewer input edges and 31% fewer directed messages, while using a larger and
  slower architecture. This is contextual evidence and cannot be used to retune
  D-016.

### EST-20261207-002 — Deadline-scoped PubMed feasibility study

- Related decision/phase/RQ: D-018; Phases 8–9 feasibility; RQ1 context.
- Dataset: checksum-frozen Planetoid PubMed public split; 19,717 nodes, 500
  features, three classes, 44,324 canonical undirected edges, and split counts
  60 train/500 validation/1,000 locked test/18,157 unassigned.
- Baseline budget: ten fixed-GCN seeds × at most 200 epochs = 2,000 epochs.
- Search budget: two methods × two constraints × one outer seed × 60 candidates
  = 240 candidate fits and at most 19,200 candidate epochs.
- Separate work: 24 fidelity fits/1,800 epochs and four compromises × three final
  seeds = 12 retrains/at most 2,400 epochs.
- Initial estimate before PubMed smoke calibration: 2–4 CPU hours, approximately
  1–1.5 GiB peak RAM, and 100–250 MiB result storage.
- Smoke calibration (artifact
  `pubmed_resource_aware_feasibility_smoke_20261207T084452Z`): 32/32 unique
  candidate evaluations, eight fidelity fits, zero final retrains, 388.00 s
  elapsed, 1,020,920 KiB maximum RSS, and 53 MiB of artifacts. Every retained
  graph had zero isolated nodes, both retention ranges were respected, and no
  test metric was evaluated or used.
- Updated full-run estimate: 2.5–4 CPU hours, about 1–1.5 GiB peak RAM, and
  approximately 0.4–0.6 GiB of ignored result artifacts. The hard candidate,
  fidelity, and final-retrain budgets remain unchanged after calibration.
- Information boundary: no PubMed predictive/test metric was observed before
  freezing raw hashes, settings, and seeds. Search/fidelity remain test-blind;
  compromises freeze before locked evaluation.
- Approval: user explicitly approved the faster PubMed route on 2026-12-07.

### EXP-20261207-004 / TEST-20261207-003 — PubMed full-graph GCN context

- Date/time: 2026-12-07 11:49:35–11:50:51 Africa/Nairobi.
- Decision/estimate: D-018 and EST-20261207-002.
- Command: `env -u PYTHONPATH .venv/bin/run-pubmed-contextual baseline
  --config configs/baseline/pubmed_gcn_contextual.yaml`.
- Smoke artifact:
  `results/baseline_confirmation/pubmed_gcn_contextual_baseline_smoke_20261207T084750Z`;
  one seed, two epochs, and zero test evaluations.
- Full artifact:
  `results/baseline_confirmation/pubmed_gcn_contextual_baseline_20261207T084935Z`;
  approximately 656 KiB.
- Protocol: checksum-validated Planetoid PubMed public split, full observed graph,
  exact D-009 two-layer 16-hidden GCN and training schedule, ten fixed seeds
  2401–2410, and no test metric used in training or checkpoint selection.
- Outcome: 10/10 runs completed; test accuracy `0.7915 +/- 0.0044`, test
  Macro-F1 `0.7883 +/- 0.0034`, validation accuracy `0.7966 +/- 0.0049`, 8,067
  trainable parameters, and median inference latency `11.34 +/- 0.39` ms.
- Boundary: each seed evaluated the locked test set exactly once after selection;
  total test evaluations were 10.
- Cost: 2,000 actual epochs (1,937 is the sum of selected best epochs); 71.08
  summed training seconds; 78.82 seconds
  external wall time; 480,180 KiB peak RSS; CPU only; zero failures.
- Checksums: source config
  `3ee5b8b67fd55850d5305b60636b460a811ce2c620573ee059730b5f11e709a5`;
  resolved config
  `073f87227ad7257a8024c78d9ac84aea39bcf9146dd38d67381de49d35470560`;
  manifest
  `ae74dc09dba9c61f9c258d3399f8b9504afb457beaf0670aec829a3571b2679f`;
  artifact set
  `c5f514475d0472ccbc0166c9062d04076c79766c6deac12956d4088a776f8add`.

### AUDIT-20261207-001 — GASSIP and EGNAS reproduction feasibility

- Decision/phase/RQ: D-019; Phase 8; future controlled RQ2.
- GASSIP: verified KDD 2024 paper and CC BY 4.0 paper license; exact reviewed
  PDF SHA-256
  `f17765bdb07f929674c89dfcc9bc85338afba5ea12dac59869dfb45af0909357`.
  Targeted searches found no authoritative public implementation or software
  license. Classification: unavailable for reproduction, published context only.
- EGNAS: cloned the official repository at commit
  `3a879036347e6d296ec678013f51816a18d850f3`; no repository license was
  present. README SHA-256
  `6dd2877b0fdd2a79b2a55492ddbd782951d99e5c3d5f8fd903af813a78c35783`.
- Compatibility attempt: `env -u PYTHONPATH .venv/bin/python
  /tmp/egnas-audit/EGNAS/main.py --help` failed before parsing arguments with
  `ModuleNotFoundError: No module named 'torch_scatter'`. No training ran.
- Irreconcilable deadline differences: released EGNAS pins PyTorch 1.13/CUDA
  11.7 while this host has PyTorch 2.6 CPU/no CUDA; its loop reads test accuracy
  every epoch; its search changes architecture/hyperparameters but not input
  edges; and its candidate/final-evaluation protocol is unmatched.
- Outcome: neither method is reproduced. GASSIP/EGNAS values may appear only in
  a separately labelled published-results table; direct conclusions use the
  locally executed full-graph GCN and matched random search. See
  `docs/BASELINE_REPRODUCTION_AUDIT.md`.

### EXP-20261207-003 — Frozen Phase 7 feasibility transfer to PubMed

- Date/time: 2026-12-07 11:51:22–13:04:35 Africa/Nairobi recorded experiment
  time; external process ended after 1 h 17 m 37 s.
- Decision/estimate: D-018 and EST-20261207-002.
- Command: `env -u PYTHONPATH .venv/bin/run-pubmed-contextual search
  --config configs/search/pubmed_resource_aware_feasibility.yaml`.
- Artifact:
  `results/resource_aware_feasibility/pubmed_resource_aware_feasibility_20261207T085122Z`;
  21 files and approximately 349 MiB.
- Search budget/audit: 240/240 unique-within-run candidates, zero candidate
  failures, zero search test evaluations, and four frozen compromises. Every
  candidate respected its integer-rounded high/wide retention bounds and created
  zero isolated nodes; 95% maps by half-up rounding to 42,108/44,324 edges.
- Primary search result: random hypervolume exceeded evolution under high
  retention (`4.0356` versus `3.5912`) and wide retention (`6.4846` versus
  `6.1931`). Evolution selected lower normalized message cost under both
  constraints, but this did not establish better Pareto-front quality.
- Fidelity: 24/24 fits and zero test accesses; 30-versus-120-epoch Spearman rho
  `0.3287`, descriptive `p=0.2969`, and top-quartile overlap 1/3. The cheap
  ranking transferred weakly.
- Pre-test boundary: four compromises froze before any final test evaluation
  under SHA-256
  `2c4df3c5e2da3d0ec228b3b8bf52780eaf4ba1a4e73cb4b8440eddc1b0b6e9f1`.
- Locked final results, conditional on outer seed 2501 and reported as mean +/-
  sample SD across final seeds 2601–2603: high evolution accuracy
  `0.7733 +/- 0.0006` versus random `0.7660 +/- 0.0035`; wide evolution
  `0.7677 +/- 0.0031` versus random `0.7513 +/- 0.0067`. Evolution was higher
  on all three paired final seeds in both constraints.
- Conditional differences: high evolution minus random was `+0.0073` accuracy,
  `+0.0080` Macro-F1, and `-0.0841` normalized messages while retaining
  `+0.0084` more edges. Wide differences were `+0.0163`, `+0.0174`, and
  `-0.2318`, while retaining `+0.0338` more edges and 15,536 more parameters.
- Test audit: 12/12 final retrains completed and each made exactly one locked
  test evaluation; test metrics were not used for search or fidelity.
- Cost: search 11,258 epochs/2,275.67 training seconds; fidelity 1,800
  epochs/331.48 seconds; finals 1,682 epochs/468.44 seconds; end-to-end recorded
  4,392.87 seconds; 1,084,836 KiB peak RSS; CPU only.
- Checksums: source config
  `bfba00c77fcdd18a548b0086240913ea24837a7b16eb1efe5c7b1ddd46061355`;
  resolved config
  `e55a836428b2aa7c99c9080ddb05ed18dab265e051b39b03fbb672f161f0ffbd`;
  manifest
  `764761822e2e394646dbf5a2768865104efcd66c1d456e355dc7a2a3e54d6442`;
  artifact set
  `f2682712c00694578f1d284bdc36ba61a4c00ff09c2a302c85e95ef069d2d200`.
- Interpretation: the final-model comparison is a positive descriptive
  evolution-versus-random signal, especially under wide retention, but it is not
  a third-dataset confirmation. Only one outer search seed was used, random had
  higher primary hypervolume, and the full-graph GCN remained more accurate with
  fewer parameters and much lower measured latency. See
  `docs/PUBMED_FEASIBILITY_RESULTS.md` for the complete claim boundary.

### EST-20261209-001 — D-020 comparative grid and CPU feasibility

- Related decision: D-020; strong baselines, four datasets,
  15 seeds, matched edge/MAC budgets, component ablation, and significance tables.
- Frozen grid: 36 baseline cells and 20 ablation cells. Fifteen paired seeds per
  cell produce 840 final seed-level outcomes: 540 baseline fits and 300 searches.
- Search work: 300 searches × 40 candidate fits = 12,000 candidate fits, at most
  720,000 candidate epochs, plus 300 final retrains/60,000 epochs. Baselines add
  at most 108,000 final-training epochs; UGS adds at most 120,000 mask-learning
  epochs across its iterative pruning rounds. Early stopping may reduce epochs
  but never the seed/candidate count.
- Flickr contract: official fixed split; 89,250 nodes, 449,878 unique undirected
  edges, 500 features, seven classes, and 44,625/22,312/22,313 train/validation/
  test nodes. All four raw SHA-256 values are embedded in the loader.
- Flickr full-GCN no-test smoke: two epochs, 16.62 s external wall time,
  1,471,016 KiB peak RSS, and 1.50 s recorded training time.
- Flickr UGS 70% no-test smoke: seven pruning rounds plus two final epochs,
  exact 314,915/449,878 retained edges, 27.11 s external wall time, and
  2,071,608 KiB peak RSS. Sparse deployment used 51,054,680 reported
  message-passing MACs and physically omitted removed edges.
- Flickr repaired-joint no-test smoke after dataset-level repair caching: six
  candidates × two epochs plus a two-epoch final fit, 77.68 s external wall,
  45.01 s search wall, exact 70% retention, one component, zero isolates, and
  6,479,304 KiB peak RSS. The earlier uncached profile took approximately 148 s;
  caching changed no repaired mask semantics.
- Conservative serial CPU estimate: approximately 10–16 days for the complete
  frozen grid on this host, with Flickr searches accounting for roughly 5–7 days
  and the official-length UGS mask stages adding substantial work. Peak measured
  memory is about 6.5 GiB;
  allow 8 GiB free and avoid concurrent Flickr searches. Expected ignored result
  storage is roughly 1–3 GiB because packed masks and candidate histories are
  retained for audit.
- Staging rule: run Cora baseline cells first, then its four ablation rows and
  repaired 90% cell; analyze completeness and failures; continue CiteSeer,
  PubMed, and Flickr only without changing the frozen method. Do not launch the
  expensive grid without explicit approval of this estimate.
- Information boundary: every profiling run used `--smoke`, made zero test
  evaluations, and cannot appear as a predictive result.

### AUDIT-20261209-001 — Official UGS source verification

- Official repository HEAD:
  `4f1b08ba6c5c5c9ffbb977cc085d72a6fe1eb7ac`, inspected from a temporary clone.
- Verified mechanics: raw trainable adjacency/weight masks, L1 subgradient,
  learned-mask magnitude thresholding, 5% adjacency and 20% weight pruning per
  iteration, base-state rewinding, and 200-epoch mask and fixed-mask stages.
- Official node-classification examples use 512 hidden channels, dataset-specific
  optimizer settings, dense adjacency masks, and read test accuracy every epoch.
  The local baseline deliberately uses the shared 64-channel matched backbone,
  tied undirected masks, validation-loss checkpointing, no search-time test
  access, exact requested graph budgets, and physically sparse deployment.
- Correction made before locked tests: mask-learning maximum increased from the
  draft 50 epochs to the official 200, with shared patience 50. This change was
  source-driven, not outcome-driven; the audit observed no locked comparative
  metric.
- Classification: modern, leakage-safe matched-study reimplementation—not an
  exact reproduction of the legacy CUDA environment. Detailed hashes and
  adaptations are in `docs/BASELINE_PROVENANCE.md`.

### EXP-20261210-001 — CiteSeer grid interruption and UGS numerical guard

- Date: 2026-12-10 Africa/Nairobi.
- Command: `env -u PYTHONPATH .venv/bin/run-evaluation-grid --dataset
  CiteSeer --part all` at source revision `2347b3b`.
- Completed boundary: 107/210 locked seed tasks completed. Task 108, CiteSeer
  UGS at 70% retention with seed 3103, stopped during mask discovery because the
  mask objective became non-finite. The failed directory contains only its
  resolved configuration; it has no manifest, seed record, or locked test
  evaluation. Later tasks were not started.
- Infrastructure check: the host had available memory, zero swap use, ample disk
  space, and normal four-thread CPU load. The failure was numerical rather than
  an out-of-memory, storage, or thermal event.
- Approved recovery: D-021 adds no optimizer, regularization, pruning, budget,
  seed, or selection change. A mask round that becomes non-finite after a valid
  checkpoint terminates at and restores the best finite validation checkpoint;
  an instability before any checkpoint remains fatal. The stop epoch and stage
  are retained in the discovery record.
- Resume rule: focused and full tests must pass, then the exact failed seed must
  complete before the restartable grid resumes. The launcher may skip only the
  107 already locked results. The failed outcome remains recorded here.
- Recovery outcome: focused UGS tests passed 6/6 and the full suite passed
  90/90. Under revision `03cd93b`, the exact seed-3103 cell completed with one
  locked test evaluation. Rounds 1--6 remained finite; round 7 recorded a
  `validation_loss` numerical stop at epoch 103 and restored its best finite
  checkpoint. A dry-run then found 108 complete and 102 pending CiteSeer tasks.

### EXP-20261210-002 — CiteSeer output-directory collision

- Date: 2026-12-10 Africa/Nairobi.
- Completed boundary: 200/210 CiteSeer tasks were locked. Task 201, repaired
  joint search at 90% retention with seed 3106, stopped before dataset loading or
  test access because the UTC clock reused the existing seed-3103 timestamp
  `20261210T092059Z` and output creation correctly refused to overwrite it.
- Existing artifact audit: the colliding directory is the complete seed-3103
  result with its manifest, pre-test record, and one locked seed record. The
  seed-3106 attempt created no directory or result and did not alter seed 3103.
- Infrastructure correction: result-directory creation now atomically retries
  the unchanged experiment ID with `_01`, `_02`, and subsequent suffixes when a
  path already exists. This changes only artifact naming; configurations,
  random seeds, training, selection, metrics, and test access are unchanged.

### EXP-20261211-001 — Complete four-dataset comparative analysis

- Date: 2026-12-11 Africa/Nairobi.
- Decision/phase: D-020 and D-021; Phase 10 result synthesis.
- Completeness checks: `run-evaluation-grid --dry-run` reported 210/210
  complete and zero pending for Cora, CiteSeer, PubMed, and Flickr. The combined
  grid contains 36/36 complete baseline cells and 20/20 complete ablation cells,
  each with paired seeds 3101--3115 and one locked test evaluation per seed.
- Flickr transfer: imported archive
  `results/flickr_results_2347b3b.tar.gz`, SHA-256
  `81eb9598af49dfc053c19b3ef4925dbb763996cba0e917f5d4268a6b2e43fe3c`.
  Archive paths were checked for absolute paths and parent traversal before
  extraction; macOS AppleDouble metadata was excluded. The post-import Flickr
  validator reported 210/210 complete.
- Analysis command: `env -u PYTHONPATH .venv/bin/analyze-evaluation`.
- Neutral presentation rerun: `results/comparative_analysis/20261211T194016Z`.
- Completeness: 840/840 locked seed-level outcomes; no incomplete statistical
  family. Smoke manifests were excluded by the required `locked_test_once`
  protocol marker.
- Primary positive result: on Flickr, repaired joint search achieved
  `49.584 +/- 0.570%` accuracy at 70% and `50.095 +/- 0.532%` at 90%. It beat
  all six requested comparators after Holm correction at both budgets. Against
  the strongest comparator, full GraphSAGE, paired median gains were `+1.941`
  and `+2.420` percentage points with adjusted `p=0.000366` for both.
- Flickr resource result: repaired joint search used 41,623,632 MP MACs at 70%
  and 53,285,848 at 90%, versus 70,219,426 for full GCN/GAT and 507,462,384 for
  full GraphSAGE. Descriptive normalized Dirichlet energy was 0.257 and 0.226.
- Negative boundary: Cora W/T/L was 0/1/5 and 0/2/4; CiteSeer 0/1/5 and 0/0/6;
  PubMed 0/2/4 and 0/1/5. Across all 48 comparisons the result was 12/7/29.
- Ablation: repair versus unrepaired joint search was significant only on Cora
  (median `+0.500` pp, Holm `p=0.046649`). Flickr repaired joint search beat
  sparsification-only by median `+5.365` pp (`p=0.000183`) but remained below
  full-graph architecture-only search.
- Analysis hashes: `analysis.json`
  `cc53b9e128007d07724fa0707acc31fcb16b870395ea8553e6dd329054d223b1`;
  generated `tables.md`
  `fb07759de06afacfc3f14f3426fee4e4b316cde4501bce350482c5c691c9044b`.
- Interpretation: statistically significant superiority is supported on Flickr
  under the frozen local protocol, not universally. Full evidence and the claim
  boundary are in `docs/COMPARATIVE_EVALUATION_RESULTS.md`.

### EST-20261218-001 — D-022 cosine/Pareto/ACO revision estimate

- Date: 2026-12-18 Africa/Nairobi.
- Authorization: the group instructed implementation of every item in the
  instructor's Phase 2 revision guide, including the optional ACO-or-BGWO path.
- Frozen choice: ACO was selected because homophily-guided pheromones map
  directly to the edge-mask genes; the guide requires ACO or BGWO, not both.
- Mandatory rerun: four component conditions at 70% retention plus repaired
  joint search at 90%, for 300 seed-level searches using seeds 3101--3115.
- Optional rerun: paired standard GA and GA+ACO repaired searches on Flickr at
  20% retention/80% sparsity, adding 30 tasks. The unchanged 540 strong-baseline
  outcomes are reused rather than retrained.
- Work bound: 330 searches x 40 unique candidates = 13,200 candidate fits, at
  most 792,000 candidate epochs, plus 330 final retrains/66,000 epochs. Recorded
  D-020 runtimes imply roughly 35--40 aggregate machine-hours and 12--18 elapsed
  hours when split across the x86 host and three M4 Pro workers.
- Feasibility proof: maximum forest-preserving sparsity is 50.17% for Cora,
  36.53% for CiteSeer, 55.52% for PubMed, and 80.16% for Flickr. Flickr at 80%
  sparsity is the only feasible requested 80--90% point; 90% is infeasible on all
  four datasets. CiteSeer's 48 input-isolated vertices cannot be connected while
  enforcing `E' subset E`.
- Gate: no locked run may begin before the versioned protocol, focused tests,
  full suite, component smokes, both Flickr hybrid smokes, and analysis dry run
  pass. Predictive outcomes cannot change the frozen method or seed count.

### EXP-20261218-001 — D-022 implementation and no-test smoke verification

- Date: 2026-12-18 Africa/Nairobi.
- Protocol: `docs/PHASE_2_REVISION_PROTOCOL.md`; decision D-022; configuration
  `configs/evaluation/phase2_revision.yaml`.
- Implemented: guide MAC equation `L*(n*d_h^2+|E'|*d_h)`, cosine-only
  maximum-spanning-forest priority, two-objective NSGA-II selection over
  validation error and guide MACs, deterministic equal-weight compromise, and
  bounded ACO pheromone evaporation/reinforcement over non-backbone edges.
- Statistical freeze: the analysis code was written before locked results. It
  requires all six strong-baseline cells per family, all four component rows,
  and all 15 paired GA/GA+ACO Flickr seeds before producing a significance claim.
- Tests: the full repository suite passed 99/99; `git diff --check` passed.
- Grid dry run: Cora 75 pending, CiteSeer 75, PubMed 75, and Flickr 105, totaling
  the frozen 330 tasks with no completed locked D-022 result.
- Cora repaired smoke: six candidates and final fit completed without test
  access; the cosine forest contained 2,630 edges, minimum feasible retention was
  49.829%, final retention was 70.008%, and the graph retained 78 components,
  zero isolated nodes, and minimum degree one.
- Cora component smokes: architecture-only, graph-only repair, and unrepaired
  joint conditions each completed the six-candidate no-test path.
- Flickr ACO smoke: six candidates and final fit completed at 20.0001% retention
  with an 89,249-edge cosine tree, one component, zero isolated nodes, and
  minimum degree one. Pheromones remained bounded (`0.64` to `1.3858`) and the
  seed record made zero test evaluations.
- Flickr standard-GA smoke: the matched non-ACO six-candidate no-test path also
  completed at 20% retention.
- Analysis dry run: an incomplete-progress report was generated successfully;
  every smoke directory was excluded by its `smoke_no_test` marker.
- Outcome boundary: these are implementation/feasibility checks only. They
  contain no locked test result and support no predictive or ACO-benefit claim.

### EXP-20261220-001 — Complete D-022 revision analysis

- Date: 2026-12-20 Africa/Nairobi.
- Decision/protocol: D-022 and `docs/PHASE_2_REVISION_PROTOCOL.md`.
- Completion: strict validation found 22/22 revised cells and 330/330 locked
  revised outcomes. They were combined with 36/36 unchanged baseline cells and
  540/540 baseline outcomes, for 870 locked outcomes.
- Flickr transfer: imported the full-run portion of
  `results/flickr_phase2_revision_b1e3902_send.zip` after ZIP and inner-archive
  integrity validation. SHA-256 was
  `78f092ad1d6f45d8e6ec0fc2815b896deaa35aee076672da59327ed390094a8c`;
  the sender commit was `b1e39023b192d020d40f10d10d69f8f1afc10e4a`.
  A no-test smoke directory and AppleDouble metadata were excluded.
- Analysis command: `env -u PYTHONPATH .venv/bin/analyze-phase2-revision`.
- Analysis directory:
  `results/phase2_revision_analysis/20261220T084746Z`.
- Strong-baseline outcome: corrected Win/Tie/Loss was 2/19/27. Significant
  wins were limited to UGS at 70% retention on CiteSeer (median `+2.900` pp,
  `p_adj=0.001526`) and Flickr (`+1.967` pp, `p_adj=0.004338`).
- Structural outcome: the repaired method introduced no additional isolated
  vertex on any dataset. Unrepaired search introduced averages of 217.13,
  488.27, 3,099.40, and 103.80 additional isolates on Cora, CiteSeer, PubMed,
  and Flickr.
- ACO outcome: at 80% Flickr sparsity, GA+ACO reached
  `45.324 +/- 1.512%` versus `44.851 +/- 1.466%` for GA, but the paired result
  was nonsignificant (`p=0.276855`, rank-biserial `0.333`).
- Analysis hashes: `analysis.json`
  `ce8b723cb96ca57d4379b492470b315995b75925a0db1d28d8c39c170c8d7c68`;
  `tables.md`
  `6621e8a48a56c464add0c209775e9fb15d7b8c42cdb35d86ccae241be93f1af3`.
- Interpretation: D-022 addresses both mandatory mathematical upgrades and the
  optional ACO pathway, but supports only dataset-specific UGS superiority and
  a graph-validity guarantee. It does not support broad SOTA or ACO-superiority
  claims.

### EXP-20261220-002 — Final reporting audit and compact evidence export

- Date: 2026-12-20 Africa/Nairobi.
- No experiment was rerun and no outcome changed. The strict analyzer was
  regenerated at `results/phase2_revision_analysis/20261220T115912Z` so its
  generated table reports protocol and audit message MAC mean ± sample SD.
- Added an implementation-matched audit-MAC definition, candidate-training
  memory bound, and 15-seed validation-only search discovery curves.
- Exported all 330 proposed-method and 540 baseline seed-level outcomes into
  `paper/GROUP16_SUPPORTING_RESULTS_2026-12-20.zip`; the compact archive is
  sufficient to recompute the paper tables, paired tests, cost uncertainty,
  and convergence curves without datasets or checkpoints.
- Verification: public repository URL returned HTTP 200 without
  authentication; full tests passed 104/104.

### EXP-20261228-001 — Real Cora development pilot

- Protocol: D-211, `configs/extension/cora_real_pilot_v1.yaml`. CPU, Cora public split, seeds 9101–9103, validation only. All 18 jobs completed with 20 unique evaluated candidates per search. The three learned teacher artifacts were shared within each seed.
- Result: learned NSGA-II averaged 78.13% validation accuracy at 83.71M operator MACs. Tuned full GCN reached 79.07% at 125.30M. Learned ranking plus architecture search reached 78.53% at 84.64M. The latter is the strongest matched control for optional-edge evolution. All 15 sparse results preserved the original 78 components and introduced zero isolates.
- Boundary and verification: zero test evaluations, 240 candidate masks/costs verified, 12 selected graph hashes verified, and 166 tests passed. Use the pilot as descriptive evidence. See `reports/cora_real_pilot_diagnosis.md` and the separate `results/extension_pilot/` outputs.

### EXP-20261228-002 — Focused Cora optimization pilot

- Protocol D-212. Cora seeds 9101–9103, validation only and four CPU threads. Completed the full GCN width frontier, verified all 18 old validation replays and three teacher caches, evaluated nested retention and five matched distillation treatments, and completed the combined and optional independent 70%/85%/95% searches.
- Result: the best measured accuracy–MAC point was fixed learned ranking at 90% with a prior architecture selection and CE, at 80.13% and 84.72M. The strongest full GCN was 79.80% and 94.00M. Their measured prepared medians were 5.061 ms and 4.190 ms. The combined joint/KD point had 78.53% and was dominated by full width-16 GCN on MACs and latency at the same mean accuracy.
- Verified: 216 recorded role/seed observations, 780 archived candidates, 168 independently timed checkpoints, 100,800 forwards in the final measured scenarios, and 174 passing tests. The pilot evidence is under results/extension_optimization_pilot. No test evaluation or confirmation run was started.
