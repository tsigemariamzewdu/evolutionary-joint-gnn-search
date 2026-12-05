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
