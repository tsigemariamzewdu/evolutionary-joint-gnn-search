# Focused Cora optimization pilot

This validation-only workflow uses the public Cora split and prior development seeds 9101–9103. It verifies the first pilot's archived identity before reproducing exact selected checkpoints. Previous search and teacher outputs remain read-only. The runner refuses to write outside results/extension_optimization_pilot and its dedicated subdirectories. The frozen protocol and planned matrix are written before fitting.

Run with the existing project environment and prior Cora pilot records and teacher probability caches. The previous compact evidence ZIP omits those caches and the individual run JSONs needed to reproduce checkpoint identities. To reproduce the optimization training on another Mac, copy the prior pilot's manifest.json, runs and teacher-cache separately, along with access to the normal Cora dataset. The Mac package contains commands and source rather than any saved checkpoint. Run benchmarks on one idle device with consistent package versions and threads.

    python scripts/run_optimization_pilot.py freeze
    python scripts/run_optimization_pilot.py frontier
    python scripts/run_optimization_pilot.py replay
    python scripts/run_optimization_pilot.py latency
    python scripts/run_optimization_pilot.py retention
    python scripts/run_optimization_pilot.py distillation
    python scripts/run_optimization_pilot.py combined
    python scripts/run_optimization_pilot.py matched-search
    python scripts/run_optimization_pilot.py report
    python scripts/run_optimization_pilot.py archive

Run the final archive command after saving test_summary.md into the output directory. To run the workflow with a smaller budget, use all --primary-only. Completed checkpoint fits and complete searches are read from their cache. Interrupted single searches repeat their fixed budget from the last completed job boundary. Use --output results/extension_optimization_pilot/mac for an independent Mac run. Old Cora logits were reconstructed using the selected validation checkpoint and verified against archived teacher probabilities. This portability check fails closed if the raw teacher reproduction exceeds its numeric tolerance. To benchmark additional models on the Mac, complete the same control set on that device before comparison.

## Selection and comparisons

The full frontier includes six fixed-width controls, the closest-width reference to the earlier 63M claim, distinct full-graph clones of compatible selected homogeneous GCNs, and an independent 20-fit homogeneous tuning sweep. Fixed GCN width controls at 8/24/48 share the same implementation while remaining outside the original evolutionary grammar. Every final fit uses the first pilot's 100-epoch, patience-15 validation-loss schedule. The teacher uses the exact old fit and is frozen before soft-target preparation. Candidate fits retain the original 60-epoch, patience-15 schedule.

The ranked retention sweep uses a single teacher, a single maximum spanning forest per seed and role-specific fixed architectures. The primary matched-cost GCN is the best full model below the old joint mean MACs. The small-GCN sensitivity control is the nearest width-sweep model by operator MACs. Distillation uses teacher and student logits on supervised training nodes, with an unchanged validation CE selection criterion. The original 70% search archives serve as their matched controls without repeating candidate fits.

The combined selection considers the frozen retention sweep for the previous NSGA-II-selected architecture under the common cap. It chooses the cheapest mean MACs within 0.5 validation points of the highest mean, independently of the KD-weight choice. The same rule selects a nonzero KD protocol from the matched joint grid, with stable IDs breaking ties. The combined comparison runs equal-budget NSGA-II, fixed-ranked architecture search and random search at the selected retention. The zero-weight diagnostic refits the exact selected combined graph and architecture to identify the KD contribution. The optional wider sensitivity consists of independent 20-fit searches at 70%, 85% and 95%, rather than a retention gene receiving more evaluations.

Each benchmark runs eval/inference mode with 50 warm-ups and five randomized-order blocks of 100 prepared forwards. A separate 100-pass end-to-end benchmark expands verified undirected pairs and transfers features/edges if applicable. Both scenarios exclude checkpoint loading. Per-model peak CPU memory is unavailable in the shared process. Teacher fitting, original-edge scoring, forest/ranking, optional search and final fit are reported separately. A changed graph may require preparing a new mask with the teacher, while downstream inference on the fixed prepared graph uses only the student.
