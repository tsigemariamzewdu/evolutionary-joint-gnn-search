# Two heterophilous graphs: rules fixed before any run

Written 26 December 2026, before the data files were read by any model.

**Why.** The review asks for larger and heterophilous graphs (graphs where linked nodes often have different
classes). It names ogbn-arxiv, Roman-Empire and Chameleon. No score of any of our methods has been seen on these
two graphs, so they are also the first check of the trained-forest rule on data that played no part in choosing it.

**Data.** `chameleon_filtered.npz` (the version without duplicated nodes) and `roman_empire.npz` from
yandex-research/heterophilous-graphs, commit a431395582e929d88271309716bea4fe24ce6318. Edges are made undirected,
self-loops and duplicates are removed, features are used as distributed. Official split 0 is used for every run, as
the other datasets have one fixed split. Results on one split do not cover split variation.

**Design.** `scripts/heterophilous_study.py` reuses `scripts/revision_study.py` without changing it: the same nine
tuned baselines (300 validation trials each), the same 300-evaluation searches, the same five forests, the same
primary selection rule, seeds 5101-5115, tuning seed 5001, 70% retention, and the same tests. The second retention
level is 50% for Chameleon. For Roman-Empire it is the lowest whole percentage at which a spanning forest fits.

**Trained forest (confirmation).** The rule is the one in FINAL_SKELETON_TEST_PROTOCOL.md: a GCN trained on the full
graph with training labels scores each edge by the probability that both ends share a class; the maximum-score forest
is protected and the rest is filled by the same score. The teacher uses the tuned full-GCN configuration. All
pruned graphs use the tuned random-forest GCN configuration, which favours no trained-forest run. Comparators, at the
second retention level: random forest + random fill, cosine forest + cosine fill, degree sampling, random removal.
All 8 comparisons (2 graphs x 4) form one Holm family. We make no prediction of a win: the rule prefers same-class
edges, and these graphs have few.

**Reporting.** Test labels are read once per frozen model. No score is read before the declared runs of that part are
complete. Every comparison is reported, wins and losses alike. Order: tuning, baselines, forests, trained forest,
searches. A part that does not finish is named as unfinished and none of its scores are quoted.

**Not covered.** ogbn-arxiv (too large for the time left), official UGS, GASSIP and AdaGLT on these graphs.
