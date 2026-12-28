# Validation-only Cora pilot

This pilot runs the six predefined Cora methods on development seeds 9101, 9102 and 9103. The public train and validation masks, row-normalized features, 70% sparse-edge budget, connectivity repair, graph and architecture encodings, operator-aware cost ceiling and architecture grammar are the production implementation.

Compared with the original full Cora confirmation schedules, the pilot uses 3 development seeds instead of 15 or 30, population 5 instead of 10, 20 candidate fits per search instead of 40, and tuning seed 9100 instead of 8100. The candidate training budget is unchanged at 60 epochs and patience 15. The teacher and final fit caps are 100 epochs with patience 15 instead of 200/50. The pilot also uses the same cheapest-within-0.5-percentage-points validation rule for the tuned full GCN and searched models. The original confirmation configuration keeps its accuracy-first tuning rule. The learned fixed GCN uses its preset architecture. Early stopping and checkpoint selection for all fits are based on validation loss.

Each of the four joint or fixed-graph search methods uses 20 unique fits per seed. The tuned full GCN uses one shared 20-fit validation sweep and has a full graph at inference. A single full-graph teacher fit is shared by the four learned methods for each seed. Across the complete pilot this is 240 search fits, 20 tuning fits, 18 final fits and 3 teacher fits. All jobs run in validation mode and use the CPU. The confirmation experiments and their statistics are separate.

## Reproduce

From the repository root in the project environment, verify local Cora and the runner:

```bash
python scripts/run_extension.py environment-check --config configs/extension/cora_real_pilot_v1.yaml \
  --output results/extension_pilot --dataset Cora --device cpu
python scripts/run_extension.py run --config configs/extension/cora_real_pilot_v1.yaml \
  --output results/extension_pilot --tier 2 --dataset Cora --seed-range 9101:9101 \
  --device cpu --workers 1 --run-real --resume
```

Inspect the first seed’s measured elapsed durations and use the same command with `--seed-range 9102:9103` for the two remaining seeds. Use a new machine-specific directory under `results/extension_pilot/` for a fresh run on another system. The root refuses a locked-test configuration. To read existing verified local results and generate plots and CSVs without refitting:

```bash
python scripts/report_cora_real_pilot.py --output results/extension_pilot
```

Teacher diagnostics use only validation-node labels on edges whose two endpoints are in the validation split. These labels describe score behavior after the pilot and do not select an edge, model or seed. A plotted Pareto front is a fixed-budget validation comparison among the measured candidates or final retrains. Validation performance is descriptive given that validation data was used in selection.
