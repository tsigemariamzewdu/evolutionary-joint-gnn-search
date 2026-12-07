# Phase 3 Summary — Configurable GNN Architecture Builder

## Purpose and status

Phase 3 creates the legal neural-architecture space that Phase 4 will search. It
does not perform architecture search or compare predictive performance. D-011
froze the grammar before implementation, and every one of its 2,025 legal
architectures completed a real-Cora CPU forward/backward validation on 2026-12-06.

## Architecture grammar

Each architecture contains:

- 2, 3, or 4 message-passing layers;
- one operator per layer from GCN, mean GraphSAGE, and GAT;
- one shared hidden width from 16, 32, and 64;
- dropout 0.0, 0.3, or 0.5 after each hidden activation; and
- an optional residual flag for depth 3–4.

Layer sequences may be heterogeneous, for example:

```text
GCN → GraphSAGE → GAT
```

All hidden layers use ReLU followed by the selected dropout. The last layer
returns class logits with no activation or dropout.

Hidden GAT layers use four concatenated heads. Because all allowed hidden widths
are divisible by four, each head has a valid equal width. A GAT output layer uses
one non-concatenated head so its output is exactly the seven Cora logits.

Residual connections operate only between consecutive equal-width hidden states.
They do not project the 1,433-dimensional input or seven-dimensional logits. A
two-layer architecture therefore cannot enable residuals because it has only one
hidden state.

## Exact cardinality

For depth 2, residuals are disabled:

```text
3² operator sequences × 3 widths × 3 dropouts = 81
```

For depth 3 and 4, residuals can be disabled or enabled:

```text
3³ × 3 × 3 × 2 = 486
3⁴ × 3 × 3 × 2 = 1,458
```

Therefore:

```text
81 + 486 + 1,458 = 2,025 legal architectures
```

Enumeration produced exactly 2,025 unique specifications and 2,025 unique
encodings.

## Fixed-length encoding

Every architecture has an eight-integer encoding:

```text
[depth, op₁, op₂, op₃, op₄, width, dropout, residual]
```

Operator codes are `0=GCN`, `1=GraphSAGE`, and `2=GAT`. Unused operator positions
contain `-1`, so a two-layer GCN is not confused with a longer architecture.
Width and dropout use indexes into their approved choice lists, and residual is
zero or one. Invalid depths, codes, padding, widths, dropouts, and residual use
fail with explicit errors. Encoding then decoding all 2,025 specifications
reconstructed the originals exactly.

## Model and cost semantics

- GCN enables normalization and model self-loops but disables cached normalization
  so the same architecture cannot silently reuse normalization for another graph.
- GraphSAGE uses mean aggregation and its standard separate root transformation.
- GAT enables model self-loops and uses four hidden attention heads or one output
  head.
- Trainable parameters are measured from the built model.
- The deployment proxy also counts directed edge messages: one per edge for
  GCN/GraphSAGE and one per attention head for GAT. GCN/GAT self-loop messages are
  included; GraphSAGE's root transformation is represented by its parameters.

On the full Cora graph, observed architecture costs ranged from:

- 23,063 to 200,903 trainable parameters; and
- 21,112 to 172,432 directed edge messages.

These are transparent proxies for later matched search and deployment analysis;
they are not yet a Phase 4 fitness penalty.

## Exhaustive Cora validation

Every legal specification was instantiated on the checksum-validated Cora graph,
produced logits of shape `[2708, 7]`, computed cross-entropy using only the 140
training labels, and completed backward propagation with gradients for every
trainable parameter.

- Expected specifications: 2,025.
- Passed: 2,025.
- Failed: 0.
- Two-layer: 81.
- Three-layer: 486.
- Four-layer: 1,458.
- Residual disabled: 1,053.
- Residual enabled: 972.
- Total validation wall time: 95.08 seconds.
- Mean forward/backward time: 0.0462 seconds per specification.
- Validation/test labels or metrics accessed: none.
- Automated repository tests after implementation: 36 passed.

Artifact path:
`results/architecture_validation/cora_architecture_space_validation_20261206T074616Z`.

Manifest SHA-256:
`bd56cd4b122c7c885954cf736e4f99d700bb1a27b649e2409e34e590aabe9995`.

Artifact-set SHA-256:
`0455d36c7ab8c74b8c20fa7ce1f1498e59a01176cb25268babca81ab8bc12210`.

## What Phase 3 establishes

Phase 3 establishes a deterministic, fully validated, search-ready architecture
space with explicit validity, encoding, parameter, and message-cost semantics.
Phase 4 may now compare evolutionary and random search over exactly the same 2,025
architectures and candidate-training protocol.

Phase 3 does not establish that any architecture is accurate, optimal, robust, or
efficient after training. Those are empirical questions for later phases.
