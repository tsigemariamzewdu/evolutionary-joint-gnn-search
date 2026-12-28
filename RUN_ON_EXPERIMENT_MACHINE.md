# Run the Group 16 journal extension on the experimental Mac

For the separate validation-only optimization workflow and cache-transfer requirements, see [Cora optimization pilot](reports/cora_optimization_pilot_protocol.md).

For the pre-run choice of A, B/B15 or C and the matched-runtime pilot, use the [prioritized confirmation guide](reports/prioritized_execution_plans.md). It also contains the UGS-free analysis commands for the same locked run directory.

Use the existing clone, Python environment, and dataset cache. The launchers require an explicit real-run flag. The audit, dry-run and synthetic checks can run before any real benchmark.

## 1. Verify and apply the implementation

Put `GROUP16_EXTENSION_IMPLEMENTATION.zip` next to the clone and run these commands from the repository root. Keep the worktree attached to its existing experiment history and keep all result folders.

```bash
git status --short
git rev-parse HEAD
bundle=$(mktemp -d)
unzip -q ../GROUP16_EXTENSION_IMPLEMENTATION.zip -d "$bundle"
(cd "$bundle" && shasum -a 256 -c CHECKSUMS.sha256)
cat "$bundle/BASE_REVISION.txt"
test "$(git rev-parse HEAD)" = "$(cat "$bundle/BASE_REVISION.txt")" &&
  git apply --check "$bundle/extension.patch" &&
  git apply "$bundle/extension.patch"
```

The base revision is `1e1d2937c8ef730e63fc07b8cee7df02bc96c67d`. If the revision differs or `git apply --check` fails, stop there. Review the diff with the team and apply the patch to a separate checkout of the indicated base or integrate the differences deliberately. The new files can coexist with earlier result folders on the Mac. Use a separate output root when any configuration, code or execution device changes. Existing output roots are tied to their configuration, source fingerprint, environment and timing mode.

## 2. Check Python, the datasets, and hardware

```bash
source .venv/bin/activate
python -m pip check
python scripts/run_extension.py environment-check --device cpu
python scripts/run_extension.py validate-configs
python scripts/run_extension.py plan --dry-run
python scripts/run_extension.py audit-existing --existing-results results
python scripts/run_extension.py run --config configs/extension/synthetic.yaml \
  --output /tmp/group16-mac-synthetic --tier 2 --resume
python scripts/run_extension.py status --config configs/extension/synthetic.yaml \
  --output /tmp/group16-mac-synthetic
```

The runtime dependencies are in `pyproject.toml`. The launcher uses the installed editable project. If the project import is missing in the activated environment, install the local project with `python -m pip install -e . --no-deps`. For figures, install the optional Matplotlib dependency if the audit reports it missing with `python -m pip install 'matplotlib>=3.10,<4'`. Linux or WSL users may replace the Python command prefix with `bash scripts/run_extension.sh`.

The file audit shows missing raw dataset files without fetching data. The real launcher checks these files before starting. The historical inventory writes `results/extension_v1/audit/`, with dispositions, possible collisions, configuration evidence and extension jobs still missing. Inspect available corrected Flickr/UGS records in `results/journal_revision/` and the raw feature checksums before any re-run. The extension output goes to `results/extension_v1/`; the frozen 870 rows and the older analyzers have their original protocol.

Use CPU for the reference commands and begin with one worker. `environment-check --device mps` checks Apple GPU availability. For an MPS trial, run the synthetic config under a separate MPS output directory and verify determinism and all operator paths. The MPS backend may reject deterministic or sparse operators. A hardware/backend change requires a new output root and rerunning each comparison on the chosen common backend.

## 3. Execute the short validation pilots

```bash
python scripts/run_extension.py run --tier 1 --dataset Cora --device cpu --workers 1 --run-real --resume
python scripts/run_extension.py run --tier 1 --dataset Flickr \
  --method fixed_gcn --method ugs_local_raw_v1 --method ugs_local_nonnegative_v1 \
  --device cpu --workers 1 --run-real --resume --time-budget-hours 4
python scripts/run_extension.py run --tier 2 --dataset Cora --device cpu --workers 1 --run-real --resume
python scripts/run_extension.py aggregate
python scripts/run_extension.py estimate-runtime --tier 2 --device cpu --time-budget-hours 24
```

Put the commands in an attached `tmux` session when needed. Start the CiteSeer and PubMed Tier 2 pilots when the Cora pilot and deadline permit. Run each by changing the `--dataset` value. Tier 1 defaults to 12 tuning tries and Tier 2 to 20, so these are sanity and runtime checks. Before a locked run, inspect `analysis/baseline_diagnostics.csv`, prediction histograms, numerical failure rows, and `analysis/pareto_points.csv`. The automated estimator uses completed, comparable same-device seed timings where available and reports missing observations as unknown.

For a validation-only measurement at the 40-candidate budget, use the following separate root. Keep its exploratory outcomes separate.

```bash
python scripts/run_extension.py run --tier 2 --dataset Cora --search-budget 40 \
  --output results/extension_v1/pilot40 --run-real --resume --device cpu --workers 1
python scripts/run_extension.py estimate-runtime --tier 3 --device cpu \
  --timing-evidence results/extension_v1/pilot40 --time-budget-hours 24
```

The estimate uses the maximum observed seed duration for each comparable group and gives serial hours. A time budget reserves at least 15 minutes or 15% for analysis and stops scheduling new seeds when the execution window expires. In-flight jobs finish, so leave extra time for a long job. Unmeasured groups and analogous historical timings should stay visibly uncertain.

## 4. Choose a locked plan before evaluating any extension test result

Use either the 30-seed primary schedule or the predeclared 15-seed minimum schedule according to time and pilot throughput. The 30-seed plan is the default. The 15-seed schedule is a separate configuration and output root. Pick one before any extension locked test score is inspected.

```bash
# Default 30-seed primary schedule
python scripts/run_extension.py run --tier 3 --dataset Cora \
  --run-real --locked-test --device cpu --workers 1 --resume
```

```bash
# Alternative 15-seed minimum schedule
python scripts/run_extension.py run --config configs/extension/journal_minimum_v1.yaml \
  --output results/extension_v1/minimum --tier 3 --dataset Cora \
  --run-real --locked-test --device cpu --workers 1 --resume
```

Repeat the same `--config` and `--output` arguments for every command against the chosen evidence root. Cora is the highest priority. If needed, run cells from that same frozen config in batches with repeated `--method` or an inclusive `--seed-range START:END`. Analysis always uses the full frozen configuration and waits for required family members before reporting corrected conclusions.

Optional follow-up from the main config, time permitting:

```bash
python scripts/run_extension.py run --tier 4 --dataset Flickr \
  --run-real --locked-test --device cpu --workers 1 --resume
python scripts/run_extension.py run --tier 5 --dataset Cora --run-real --device cpu --workers 1 --resume
```

The arXiv entries in the matrix point to the pre-existing, distinct `scripts/arxiv_study.py` protocol. Consult `docs/ARXIV_STUDY_PROTOCOL.md` and check its Mac cache/outcomes before re-running. Official UGS reference cells similarly point to the author-code and sparse-port studies. The runner executes the two named local UGS variants. Any original-protocol benchmark belongs with its own evidence and split.

To collect latency/memory, use `--timings` and one worker on an idle machine, specified before the chosen run root is created. The timing mode synchronizes MPS/CUDA, uses five warm-ups and 30 model forwards, and records process maximum RSS and CUDA peak allocated memory where available. Start separate single-seed processes for a per-seed RSS measurement; otherwise RSS includes earlier work in that process. A historical or extension test score should not be reread just to obtain timings. Prefer validation-only pilots for separate timing studies.

## 5. Monitor, resume and retry

```bash
python scripts/run_extension.py status --tier 3 --matrix /tmp/group16-tier3-status.csv
tail -f results/extension_v1/run-log.jsonl
python scripts/run_extension.py retry-failed --tier 3 --dataset Cora \
  --device cpu --workers 1 --run-real --locked-test
```

Use Ctrl-C, then repeat the original command with `--resume`. The runner reuses only verified seed records under the same identity and retries an unfinished search from the start of that seed. It uses per-seed locks, atomic records and separate failure files. If a stopped job has a final-test boundary marker but no completed record, its status is `blocked_test_boundary`. Investigate the marker and preserve the record. Automatic retry never rereads that test. Out-of-memory failures are logged with the job identity. Changing backend, cache inputs or seed schedules requires a distinct output root and compatible new evidence.

## 6. Analyze and send the compact evidence back

```bash
python scripts/run_extension.py aggregate
python scripts/run_extension.py statistics
python scripts/run_extension.py pareto
python scripts/run_extension.py figures
python scripts/run_extension.py export-paper-artifacts
```

For the 15-seed alternative, append `--config configs/extension/journal_minimum_v1.yaml --output results/extension_v1/minimum` to these commands. The export writes `GROUP16_FINAL_EVIDENCE.zip` inside that output root. Include the audit results or historical supporting files separately if the paper cites them. The compact archive contains seed metrics, diagnostic and failure tables, corrected tests, candidate validation records, vector plots with underlying CSVs, LaTeX and provenance. It includes no dataset files, teacher cache or model checkpoints. Use a new `--archive` filename to make a later export. Compare the current claim-verification report against the manuscript before submitting.
