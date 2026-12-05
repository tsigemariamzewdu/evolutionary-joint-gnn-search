# Repository Instructions

## Scope and sources

- This repository studies evolutionary joint optimization of input-graph structure and GNN architecture.
- Read `docs/RESEARCH_CONTEXT.md`, `docs/RESEARCH_DECISIONS.md`, and `docs/IMPLEMENTATION_PLAN.md` before changing research code or experimental protocols.
- Treat the two root PDFs as source documents. The literature review defines the evidence boundary; the publication guide is a presentation guide, not permission to overstate evidence.
- Keep input-graph topology (data edges) distinct from neural-architecture topology (operators, depth, and neural connections).

## Phase control

- Work in the ordered phases in `docs/IMPLEMENTATION_PLAN.md`; satisfy each phase's acceptance criteria before advancing.
- Do not begin Phase 1 until the research group approves the initialization artifacts.
- Do not silently finalize a proposed algorithmic choice. Record consequential choices in `docs/RESEARCH_DECISIONS.md` and request approval where indicated.
- Estimate candidate count, training work, memory, and wall-clock cost before any expensive search or experiment.

## Research integrity

- Never fabricate results, citations, measurements, successful reproductions, or novelty claims.
- The gap is a controlled comparison of discrete evolutionary joint optimization and differentiable joint optimization under matched conditions. Do not claim joint graph/architecture optimization is unprecedented or that this method is first.
- P1–P5 are planned capabilities until implemented and demonstrated.
- Train weights with training data; use validation data for model/search choices; keep test labels and metrics out of all selection, tuning, early stopping, and search decisions.
- Prevent leakage in graph scoring and candidate evaluation. State whether any transductive use of features or topology is allowed; never use validation/test labels to construct masks.
- Preserve undirected symmetry. State conventions for unique edges, reverse edge pairs, duplicates, and self-loops.
- Enforce and record explicit search budgets. Separate search cost, final retraining cost, and inference/deployment cost.
- Use repeated runs and report uncertainty. Record unsuccessful runs, deviations, limitations, and raw outcomes in `docs/EXPERIMENT_LOG.md`.
- A method is reproduced only after its implementation, protocol, and evaluation have been verified. Small citation graphs do not demonstrate large-scale scalability.

## Engineering practice

- Keep datasets, models, training, sparsification, representations, fitness, search, metrics, and experiment orchestration modular.
- Put experiment settings in versioned configuration files; avoid hidden constants and mutable global configuration.
- Make CPU execution the baseline and CUDA optional. Set and record all relevant seeds, split identifiers, hardware, software versions, runtime, and resolved configuration.
- Add focused tests for graph symmetry/counting, mask validity, chromosome encode/decode/repair, budget enforcement, deterministic seeding, and train/validation/test isolation.
- Prefer simple typed Python with clear mathematical docstrings over unnecessary frameworks or abstractions.
- Explain non-obvious research and implementation decisions in beginner-accessible language.
- Do not commit generated datasets, model checkpoints, search artifacts, or large result files unless an explicit artifact policy approves them.

## Change discipline

- Keep changes within the current phase and preserve unrelated work.
- Update `docs/RESEARCH_DECISIONS.md` when a decision is proposed, approved, rejected, or superseded.
- Append actual runs to `docs/EXPERIMENT_LOG.md`; never overwrite inconvenient outcomes.
- A change is complete only when its phase acceptance criteria and relevant tests pass, with limitations documented.
