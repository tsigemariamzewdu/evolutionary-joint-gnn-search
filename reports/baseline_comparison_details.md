# Baseline comparison and historical reuse

## What caused the Flickr result

The frozen 70%-edge local UGS cell contains seeds 3101–3115. Reading the frozen JSONL reproduces the same test accuracy for all 15 seeds, **0.4234302938**, and the same macro-F1, **0.0849919263**. The local official Flickr test labels contain **9,448 class-6 nodes among 22,313**, or **42.3430287%**. Predicting class 6 for every test node gives that accuracy and a seven-class macro-F1 of (2p/[7(1+p)]), approximately 0.084992. The frozen summaries do not contain prediction vectors. The exact accuracy and F1, together with the development diagnostic, provide strong evidence of the historical collapse. The 90%-retention UGS cell has different seed accuracies, so the exact collapse statement applies specifically to 70%. The preprocessing correction applies to both retentions and all methods on Flickr. [Frozen records](../results/frozen_submission_20261220/per_seed_outcomes.jsonl) · [Historical preprocessing audit](../docs/FLICKR_PREPROCESSING_AUDIT.md)

The controlled validation audit directly reproduced single-class predictions on row-normalized Flickr for all three seeds. Raw-feature UGS averaged **47.38%** validation accuracy and predicted **4–7 classes**, against **42.39%** and **one class** with row normalization. Standard deviation of the input features changed from **1.6933 raw** to **0.0038 normalized**. The diagnosis switches preprocessing before training and hides test targets. This establishes preprocessing as a cause of collapse in the validation reproduction. An additional plausible mechanism is that unconstrained negative edge-mask weights invalidate GCN degree normalization. The development audit observed numerical stops in 21 of 21 normalized rounds and in the first round on two raw-feature seeds. The 105 frozen 70% mask rounds in older seed logs lack a numerical-stop field. Those historical diagnostics cannot establish how often negative degree or nonfinite loss occurred in the original runs. [Diagnostic code](../src/joint_gnn_search/experiments/flickr_preprocessing_audit.py#L89) · [Historical audit](../docs/FLICKR_PREPROCESSING_AUDIT.md)

## Baseline identity and execution

| Baseline | Code and comparability |
|---|---|
| Historical local UGS | Width-64 two-layer local GCN. It used normalized Flickr features, tied edge and weight masks, 5% iterative edge pruning, 20% iterative weight pruning, masked-gradient training and rewinding. Historical mask/final caps were 200 epochs with patience 50. At 70%, it is diagnostic historical evidence. |
| `ugs_local_raw_v1` | Raw Flickr input with the original local mask mechanics. The extension uses the 60/15 discovery schedule and 200/50 final schedule, exact unique-edge target, validation-loss checkpointing and a hard diagnostic failure on numerical stops. This isolates the current local pipeline without a nonnegativity guard. It runs in validation Tier 1. |
| `ugs_local_nonnegative_v1` | The same extension local method with soft edge weights clamped at zero before GCN normalization and before pruning. It changes mask optimization and is labeled a local variant. Weight masks still prune, but inference uses dense linear kernels and gets no dense-weight MAC discount. A healthy validation pilot is required before interpreting a locked baseline. |
| Official-reference UGS | Author code or a labeled compatibility port. The author algorithm jointly prunes graph and model weights. The citation GCN command uses width 512 and fixed published hyperparameters. Graph retention after seven official rounds is around 70%, with rounding and weight sparsity differing from the local exact-edge protocol. The original training/checkpointing conventions and the independently pinned upstream commit must be disclosed. |

References for the table are the [frozen baseline YAML](../results/frozen_submission_20261220/baselines.yaml), [extension variants](../src/joint_gnn_search/experiments/extension_fit.py#L148), [discovery path](../src/joint_gnn_search/experiments/extension_fit.py#L379), [UGS paper](https://arxiv.org/abs/2102.06790) and [author implementation](https://github.com/VITA-Group/Unified-LTH-GNN).

The Mac has a CPU compatibility wrapper for the authors’ Cora and CiteSeer implementations. The repository documents an edge-list port for PubMed and also exposes Cora/CiteSeer in that port for parity checks. The dense citation-graph implementation is impractical for Flickr on 48 GB because a single float32 adjacency takes about 29.7 GiB and the training path needs several arrays. Flickr has no author recipe and uses a local sparse-port adaptation with raw features and PubMed settings, with an MPS-specific port available in the repo. Check the exact installed dependency stack and upstream checkout before executing a reference run. The authors have a separate ogbn-arxiv implementation using a different GNN. The extension has no official-UGS arXiv launcher. The author-code wrappers' optional final-test mode fills the test slot during the last fixed-mask round, whose upstream loop evaluates it by epoch even though the reported epoch is chosen by validation and one result is stored. Keep that access policy separate from extension locked tests. [Dense wrapper](../scripts/run_official_ugs_cora.py#L79) · [Sparse-port settings and validation](../docs/UGS_SPARSE_PORT_PROTOCOL.md) · [MPS port](../scripts/run_ugs_sparse_port_gpu.py) · [Author dataset support](https://github.com/VITA-Group/Unified-LTH-GNN#implementation)

## How the comparison avoids inheriting a broken win

The extension analysis reads verified records from its own output manifest and run directory. The historical audit writes a separate inventory and reports `historical_reused: 0`. A currently collapsed local UGS stratum with a single-class seed is withheld from its UGS significance family and from principal Pareto computation as an entire method group. Standard seed-level and diagnostic tables retain the run. `pareto_exclusions.csv` gives the disposition and reason. All primary tuned-simple-baseline comparisons are independent of local UGS. The fixed `no_ugs` analysis profile creates a second complete view of all other methods from the same verified records and logs every excluded UGS job. It writes to `analysis_no_ugs/` and never changes the training config, existing records, or standard report. [Audit boundary](../scripts/run_extension.py#L305) · [Analysis gating](../src/joint_gnn_search/experiments/extension_analysis.py#L81) · [UGS-free analysis configuration](../configs/extension/analysis/no_ugs.yaml)

## Reuse on the Mac

| Source | Reusable evidence and conditions |
|---|---|
| `results/frozen_submission_20261220/` and the frozen Phase 2 analysis | Verify archived checksums. Use the citation-graph outcomes and original cost convention for an explicitly historical comparison. Label the 240 normalized Flickr outcomes superseded for raw-feature claims. The 70% historical UGS cell is useful as failure evidence. |
| `results/evaluation_baselines/`, `results/evaluation_ablation/`, `results/phase2_revision/` | Use for original-protocol analysis if a complete set of actual seeds, labels, code, data preprocessing, split, graph input, provenance and one-test-read metadata match. Smoke, pretest, duplicate, ambiguous and failed artifacts are inventory evidence. The Phase 2 historical analyzer is frozen at the old 15-seed set even if a newer runner config lists 30. |
| `results/journal_revision/revision_study/outcomes.jsonl`, `official_ugs/`, `backbone_study/`, `arxiv_study/` | Verify file presence and source manifests on the Mac. These directories were absent locally. Reuse each complete seed set for its own native analyzer and verified study. A corrected raw-Flickr run cannot substitute for a different architecture, budget, split or selection rule. The historical arXiv study supports a separate learned-ranking statement. |
| `results/extension_v1/<chosen scope>/` | Exact compatible outcomes resume when config, source, environment, device/timing mode, dataset fingerprint and record/test-marker hashes match. Analyze the same verified directory repeatedly without training. |

Rerun when the protocol changes, a run used the wrong preprocessing, records cannot prove compatibility, or mandatory paired seeds are missing. A test-boundary marker without a completed seed blocks automatic repeat because the test labels may already have been evaluated. Preserve and review that disposition.

The following historical commands only analyze existing records. Run each only when the named compatible input is present. Historical analyzers write their own labeled analysis files.

```bash
python -m joint_gnn_search.experiments.analyze_phase2_revision \
  --baseline-root results/evaluation_baselines --revision-root results/phase2_revision \
  --output-root results/phase2_revision_analysis
python scripts/revision_study.py --analyze Cora
python scripts/revision_study.py --analyze CiteSeer
python scripts/revision_study.py --analyze PubMed
python scripts/arxiv_study.py --analyze
```

The revision analyzer writes stored per-method mean test accuracy, SD, historical MAC fields and paired statistics to `analysis_<dataset>.json` after checking the old expected groups. To regenerate its historical accuracy–MAC points without retraining, read `table` from that report, keep rows with a recorded `macs` value, and compare the pairs `(mean, macs)` within that dataset. For example, a row is dominated if another row has mean accuracy at least as high and MACs at most as high, with at least one strict inequality. Open the CSV below in a spreadsheet or scatter plot, with MACs on the x-axis. Historical unlabeled upstream costs and the original proxy remain out of this plot. The historical analyzer has its own UGS attachment logic, so treat any resulting historical p-values as provenance-specific. [Historical analysis implementation](../scripts/revision_study.py#L360)

```bash
python - <<'PY'
import csv, json
from pathlib import Path

source = Path("results/journal_revision/revision_study/analysis_Cora.json")
data = json.loads(source.read_text())
rows = [row for row in data["table"] if row["macs"] is not None]
for row in rows:
    row["nondominated"] = not any(
        other["mean"] >= row["mean"] and other["macs"] <= row["macs"]
        and (other["mean"] > row["mean"] or other["macs"] < row["macs"])
        for other in rows
    )
fields = ["kind", "method", "retention", "mean", "sd", "macs", "nondominated"]
with source.with_name("historical_pareto_Cora.csv").open("x", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
PY
```
