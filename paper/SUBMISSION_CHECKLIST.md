# Submission Checklist

## Completed in the repository

- [x] Abstract states the four-dataset, 15-seed protocol, positive Flickr result, MAC outcome, and negative transfer boundary.
- [x] Introduction motivates the problem, identifies the comparative gap, lists contributions, and provides a roadmap.
- [x] Related work covers full GNNs, graph sparsification, DropEdge, UGS, evolutionary NAS, GASSIP, and the controlled comparative gap.
- [x] Method defines the joint vector chromosome, spanning-forest repair, hard edge/MAC constraints, information boundary, and Big-O complexity.
- [x] Experiments state four dataset contracts, 70%/90% budgets, all six requested baselines, 15 paired seeds, metrics, Wilcoxon/Holm procedure, and hardware boundary.
- [x] Results report mean ± sample SD accuracy, train/inference edge retention, train/inference message-passing MACs, and normalized Dirichlet energy.
- [x] Full paired Wilcoxon, rank-biserial, and Win/Tie/Loss tables are generated from the 840 locked seed records.
- [x] The four-row component ablation includes Holm-adjusted $p$-values on all four datasets.
- [x] Flickr positive results and citation-graph negative results match the complete analysis artifact.
- [x] GASSIP and EGNAS are labelled published/unmatched and not reproduced.
- [x] Limitations cover internal, statistical, construct, external, hardware, and comparative validity.
- [x] Exact commands and the allowed/forbidden claim boundary are included.
- [x] Regenerated Word/PDF files have been visually inspected after the final Markdown edit; the PDF is 15 pages and the SVG figure and principal tables render correctly.
- [x] The repository test suite passes (91/91) and `git diff --check` is clean after the final report build.

## Author actions required before upload

- [ ] Confirm the exact paper title.
- [ ] Confirm author order, institutional affiliation, department, city/country, and corresponding-author email.
- [ ] Replace the provisional group contribution sentence with an author-approved CRediT statement if the venue requires one.
- [ ] Select the target venue or assignment template and apply its page limit, margin, heading, reference, and anonymization rules.
- [ ] Decide whether student registration numbers belong on the title page; they are normally assignment metadata, not publication metadata.
- [ ] Create a public repository release and immutable archive such as Zenodo, then insert the real URL/DOI. Do not claim public availability before this exists.
- [ ] If double-blind review is required, anonymize authors, repository links, local paths, Git history references, and artifact metadata.
- [ ] Check every reference against the publisher record and apply the venue’s required citation style.
- [ ] Inspect every table and the pipeline figure in the final PDF at 100% zoom.
- [ ] Run spelling/grammar and similarity checks under the institution’s approved process.
- [ ] Confirm the submission portal deadline and timezone, then upload early enough to validate the generated PDF.

## Claims that must remain unchanged without a new experiment

- Repaired joint search significantly beats all six requested baselines on Flickr at both 70% and 90% retention under the frozen local protocol.
- The result does not generalize to Cora, CiteSeer, or PubMed.
- Architecture-only full-graph search remains more accurate than repaired joint search in the 70% ablation.
- Connectivity repair significantly improves accuracy over unrepaired joint search only on Cora; elsewhere it is a validity guarantee without a significant predictive gain.
- Message-passing-MAC and Dirichlet-energy differences do not prove wall-time, energy, robustness, or causality.
- GASSIP and EGNAS were not reproduced.
