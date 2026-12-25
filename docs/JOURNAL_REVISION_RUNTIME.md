# Estimated Mac runtime

Planning estimate, 25 December 2026. Mac M4 Pro, 14 cores, 48 GB, CPU.

## Totals

| Plan | One job at a time | 3x parallel speed-up |
|---|---:|---:|
| Everything, current GCN code | about 1,120 h | about 16 days |
| Everything, faster GCN code | about 580 h | about 8 days |
| **Reduced Flickr plan, faster GCN code** | about 340 h | **about 5 days** |

Non-stop days. The 3x speed-up is an assumption based on earlier parallel runs.
Timing measurements must be run alone and are not included.

**Reduced Flickr plan:** tune with half the budget, and run the controls and
forest ablation at one retention level with 5 seeds. Halving the tuning budget
would have to apply to every method equally.

## Breakdown (hours, one job at a time, faster GCN code)

| Dataset | Tune baselines | Final baselines | Revised method | Search controls | Forest ablation | Total |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 2 | 1 | 4 | 9 | 4 | 21 |
| CiteSeer | 2 | 1 | 4 | 9 | 4 | 21 |
| PubMed | 7 | 3 | 18 | 36 | 18 | 82 |
| Flickr | 73 | 28 | 90 | 180 | 90 | 461 |

## Assumptions

- 40 tuning configurations per method, one tuning seed, 200 epochs. Three
  full-graph methods, four sparse methods at two retentions, and UGS counted as
  11 fits across both retentions.
- Revised method: 300 evaluations of 60 epochs, 15 seeds, two retentions.
  Controls are random search and graph-only search. Four extra forests, 150
  evaluations each, one retention.
- Planning seconds per epoch: 0.03-0.04 on Cora and CiteSeer, 0.12-0.15 on
  PubMed, and on Flickr 1.5 with the current code or 0.6 at width 256 with the
  faster code.
- Measured GCN speeds behind these: Flickr width 64, 0.26 s; width 512, 3.0 s
  now and 1.2 s with the faster code. Outputs and gradients of the faster
  calculation matched PyG to about 5e-7. It is not in the project yet.

## Not covered

Chameleon, Roman-Empire, and ogbn-arxiv; GAT and GraphSAGE at large widths; the
official ports; and longer training. The audit suggests Flickr GCN needs more
than 200 epochs, which would increase the Flickr figures.
