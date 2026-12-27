# GASSIP: attempted, not reproduced

27 December 2026. No public code was found (GitHub, the full text of the paper, and the AutoGL list were checked), so
`scripts/gassip_port.py` was written from the paper. The paper does not state the widths, learning rates, dropout,
weight decay, initial mask values, or retraining length of GASSIP. We chose them.

Ten settings were tried on Cora with one seed. All test labels were hidden. Before the pilot had finished, we decided to use the port
only if it reached about the accuracy of a tuned GCN (83.0% on the same held-out nodes) at its own sparsity.

- At its own threshold the port removed no edge in eight settings and every edge in two. The paper reports
  removing 7% to 17% of Cora's edges.
- The best setting reached 82.3% on the held-out nodes, with every edge kept. That is not a sparsification result.
- Forced to keep the 70% highest-ranked edges, it fell to at most 77.3%. In two settings checked further, the ranking
  kept only 29% and 5% of the edges that touch a training node; random edges with the same models gave 78.1% and 76.1%.

We therefore did not reproduce GASSIP, ran no final test, and report no comparison with it. This says nothing about the
authors' own implementation: the difference may come from the settings we had to choose.
