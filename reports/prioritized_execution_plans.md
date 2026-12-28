# Prioritized confirmation and Mac commands

The default locked comparison emphasized Cora to keep 30 paired seeds and the full reviewer-facing method set within the original time constraint. It is the smallest citation graph by node count and already has a compatible validation tier. The choice was about workload, as the earlier reported tuned GCN result on Cora outperformed the joint search. A Cora-only confirmation supports Cora claims. It supplies no new locked evidence for CiteSeer, PubMed or Flickr. [Historical audit](extension_audit.md)

## Dataset support

| Dataset | Learned evolutionary search | What limits interpretation or execution |
|---|---|---|
| Cora | Supported, public split | A common 70% target keeps 3,695 edges and protects the 2,630-edge forest. |
| CiteSeer | Supported, public split | 70% keeps 3,186 edges for a 2,889-edge forest; about 63.47% is the feasibility floor. Existing isolates remain. |
| PubMed | Supported, public split | 70% keeps 31,027 edges for a 19,716-edge forest. More nodes and messages make pilot timings important. |
| Flickr | Supported, PyG official split and raw features | 70% keeps 314,915 edges for an 89,249-edge forest. A 20% protected graph is feasible, but the default 20% tier deliberately uses fixed ranking approaches. The 70% joint run is Plan C only. Large full-graph teacher/student fits, attention memory, and CPU/MPS determinism require on-device checks before scaling up. |
| ogbn-arxiv | Separate historical protocol | Extension planner sets `existing_arxiv_runner_required`, and the extension executor only accepts feasible jobs. Existing arXiv code uses an official time split and fixed-backbone study. Its outcomes cannot establish an extension learned-evolution result. |

All four runnable graphs are transductive with fixed public or official masks. Approved raw cache files and checksums, the expected undirected edge count and the observed forest size must match. The CPU is the reference device. Apply the same device across every comparator within a dataset. [Dataset registry](../src/joint_gnn_search/experiments/extension_protocol.py#L18) · [Graph checks](../src/joint_gnn_search/experiments/extension_fit.py#L91)

## Frozen choices before test access

The **11 core methods** are tuned full GCN/GAT/GraphSAGE, tuned random edge pruning and DropEdge, cosine and learned ranked forests, cosine joint evolution, learned joint evolution, learned equal-budget random joint search, and learned architecture search on a fixed ranked graph. The **16-method scope** adds the nonnegative local UGS comparator, local exact-budget DSpar, fixed-architecture graph search, full-graph architecture search and unrepaired joint search. Pre-run validation pilots are common to all scopes.

| Plan | Scope | Paired seeds per dataset | Jobs | Training invocations / mask rounds |
|---|---|---:|---:|---:|
| **A. Minimum** | Cora, 11 core methods | 15 | 165 | 2,780 |
| **B. Balanced** | Cora, CiteSeer, PubMed, 11 core methods | 30 | 990 | 16,080 |
| **B15. Fallback for B** | Same three citation graphs and methods | 15 | 495 | 8,340 |
| **C. Complete across supported datasets** | Cora, CiteSeer, PubMed, Flickr, all 16 methods | 30 | 1,920 | 37,280 |

The earlier **full Cora** alternatives of 240 jobs with 15 seeds and 480 with 30 seeds remain useful when you need the complete method suite on a single graph. Start the 11 core rows first within the chosen full configuration. Secondary ablations, the 20% medium-scale tier and exploratory objective variants come after the primary controls. Scope A is defensible for a narrow one-dataset replication and a corrected baseline comparison. Choose B or B15 for a claim across the citation benchmarks. Choose C only if the Mac's Flickr and full-search pilots support the workload. A and B intentionally support conclusions independently of any UGS score. They still require the targeted Flickr diagnostic to address why the previously reported comparison failed.

## Budget calculation and decision

For one dataset and (S) seeds, the core scope costs (5(40)+S[4(40)+11+1]=200+172S) training operations. The 16-method scope costs (5(40)+S[7(40)+7+16+1]=200+304S). Each consists of shared tuning, per-seed candidate fits, any UGS mask rounds, finals, and a shared teacher. The actual epochs and cost per fit depend on architecture, graph, and early stopping.

For wall time, estimate `T(d)=sum(tuning sweeps)+S×[sum(search times)+sum(final times)+teacher time+UGS discovery time]` by dataset (d), then sum datasets and leave an analysis reserve. With a representative 40-candidate pilot, the CLI estimates each pending method from verified same-source, same-host/device records with matching training and search settings. It multiplies the maximum observed job duration by its pending count. A pilot seed can include cache creation and startup or can hit caches. Sampling both provides useful bounds. This serial projection does not assume ideal parallel speedup and can overestimate by repeatedly counting cold-cache work. If a group is unmeasured, the CLI marks it unknown. A 20-candidate pilot establishes basic feasibility only. Do not treat its duration as an exact 40-candidate estimate.

Choose the longest scope whose observed wall time, failure rate and memory support completion *before* test access. Compare 30 and 15 by running the estimate commands below against the same validation timing root. Using `--time-budget-hours` reserves at least 15 minutes or 15% and limits submission of new jobs. An in-flight seed can continue past the scheduling cutoff. Use one worker for timing, measure representative CPU jobs, and check the output footprint before any 30-seed Flickr run. RSS is a process high-water mark. For per-job memory use a fresh process during the validation pilot. [Estimator and scheduling](../scripts/run_extension.py#L139)

## 1. Apply the transfer patch safely

From the Mac repo root, with the regenerated ZIP in its parent directory:

```bash
git status --short
bundle=$(mktemp -d)
unzip -q ../GROUP16_EXTENSION_IMPLEMENTATION.zip -d "$bundle"
(cd "$bundle" && shasum -a 256 -c CHECKSUMS.sha256) &&
  test "$(git rev-parse HEAD)" = "$(cat "$bundle/BASE_REVISION.txt")" &&
  git apply --check --whitespace=error "$bundle/extension.patch" &&
  git apply --whitespace=error "$bundle/extension.patch"
```

If the check stops, examine the checkout and proceed on the pinned base or merge the patch deliberately. Leave data and earlier result roots available for the audit. Use the same verified environment for all locked jobs. [Main transfer guide](../RUN_ON_EXPERIMENT_MACHINE.md)

## 2. Verify the environment and audit the existing data

```bash
source .venv/bin/activate
python -m pip check
python scripts/run_extension.py environment-check --device cpu
python scripts/run_extension.py validate-configs
python scripts/run_extension.py audit-existing --existing-results results
```

The transfer guide covers editable installation and the Matplotlib extra if missing. Save the audit inventory and inspect diagnostics and preserved official-reference provenance.

## 3. Run the short Mac validation pilots

```bash
python scripts/run_extension.py run --tier 2 --dataset Cora --device cpu --workers 1 --run-real --resume
python scripts/run_extension.py run --tier 2 --dataset CiteSeer --device cpu --workers 1 --run-real --resume
python scripts/run_extension.py run --tier 1 --dataset Flickr \
  --method fixed_gcn --method ugs_local_raw_v1 --method ugs_local_nonnegative_v1 \
  --device cpu --workers 1 --run-real --resume
python scripts/run_extension.py aggregate
```

Inspect `results/extension_v1/analysis/baseline_diagnostics.csv` and job failures. For the timing-only fit at the full budget, retain the same training schedules. These examples start with one validation seed per method. Expand to 8111–8112 if first observations are variable. The following loop is for decisions about B/B15. Run only Cora for A, or add Flickr and the five secondary methods for a Plan C assessment.

```bash
timing=results/extension_v1/pilot40
timing_cfg=configs/extension/confirmation_timing_v1.yaml
core=(tuned_gcn tuned_gat tuned_sage random_pruning dropedge cosine_ranked_forest learned_ranked_forest cosine_joint_operator learned_forest_joint_nsga2 learned_joint_random learned_fixed_graph_architecture)
core_args=()
for method in "${core[@]}"; do core_args+=(--method "$method"); done
for dataset in Cora CiteSeer PubMed; do
  python scripts/run_extension.py run --config "$timing_cfg" --output "$timing" \
    --tier 2 --dataset "$dataset" --seed-range 8111:8111 "${core_args[@]}" \
    --device cpu --workers 1 --run-real --resume
done
for scope in a b b_15 c; do
  python scripts/run_extension.py estimate-runtime --config "configs/extension/confirmation_${scope}_v1.yaml" \
    --output "results/extension_v1/confirmation_$scope" --tier 3 \
    --timing-evidence "$timing" --device cpu --time-budget-hours 24
done
```

Replace 24 with the actual available wall-clock hours. For a broader timing pilot without the core filter, use `--config "$timing_cfg" --output "$timing" --tier 2 --dataset Flickr --seed-range 8111:8111` with the same execution flags and track each method’s memory/failures. Repeat for any other unmeasured full-scope group. Pilot training checks the device path with validation labels only.

## 4. Choose one locked scope and execute it

The snippet shows B. Set `scope=a`, `scope=b_15` or `scope=c` instead **before** the first locked run if the chosen plan differs. Reuse these exact paths for future resume and analysis. Use Bash for all snippets with arrays.

```bash
scope=b
cfg="configs/extension/confirmation_${scope}_v1.yaml"
out="results/extension_v1/confirmation_$scope"
python scripts/run_extension.py plan --config "$cfg" --output "$out" --tier 3 --dry-run
python scripts/run_extension.py run --config "$cfg" --output "$out" --tier 3 \
  --device cpu --workers 1 --run-real --locked-test --resume
```

For C, you can prioritize the 11 core rows with `"${core_args[@]}"` using the already defined Bash array, then repeat the exact unfiltered command above. Analysis still checks every group in the frozen C scope. A dataset slice is runnable via repeated `--dataset`. That filter never changes the evidence scope for subsequent analysis.

## 5. Monitor, resume and export

```bash
python scripts/run_extension.py status --config "$cfg" --output "$out" --tier 3 --matrix /tmp/group16-confirmation-status.csv
tail -f "$out/run-log.jsonl"
```

After interruption, repeat the same `run` command with `--resume`, config, dataset scope and device. The following retry examines failed jobs. A job marked `blocked_test_boundary` needs inspection, because it might already have read test targets.

```bash
python scripts/run_extension.py retry-failed --config "$cfg" --output "$out" --tier 3 \
  --device cpu --workers 1 --run-real --locked-test
for report in statistics pareto figures export-paper-artifacts; do
  python scripts/run_extension.py "$report" --config "$cfg" --output "$out"
done
python scripts/run_extension.py figures --config "$cfg" --output "$out" \
  --analysis-config configs/extension/analysis/no_ugs.yaml
python scripts/run_extension.py export-paper-artifacts --config "$cfg" --output "$out" \
  --analysis-config configs/extension/analysis/no_ugs.yaml
```

The standard ZIP is `$out/GROUP16_FINAL_EVIDENCE.zip` and the independent UGS-free ZIP is `$out/GROUP16_FINAL_EVIDENCE_NO_UGS.zip`. An export with an existing ZIP requires a new `--archive` path. Use the same locked config for analysis to preserve comparison families, and keep pilot and historical evidence separately identified.
