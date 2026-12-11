# Final Paper Package

This directory contains the submission-oriented synthesis of the completed experiments.

## Files

- `FINAL_MANUSCRIPT.md`: authoritative editable manuscript.
- `FINAL_MANUSCRIPT.docx`: generated review copy for word processors.
- `REVIEW_COPY.pdf`: generic A4 review rendering; it is not a venue template.
- `REVIEW_COPY.html`: browser-renderable source of the generic PDF.
- `figures/search_pipeline.svg`: editable method and leakage-boundary figure.
- `figures/joint_chromosome_repair.svg`: editable vector chromosome and repair figure.
- `STATISTICAL_APPENDIX.md`: complete generated outcome, Wilcoxon, and Win/Tie/Loss tables.
- `RESUBMISSION_RESPONSE.md`: point-by-point response to the grading comment.
- `GROUP16_RESUBMISSION_PACKAGE_2026-12-11.zip`: upload-ready bundle of the manuscript, PDF, response, statistical appendix, SVG figure, and editable sources.
- `AUTHOR_METADATA.md`: student roster and metadata still requiring author confirmation.
- `SUBMISSION_CHECKLIST.md`: completed checks and the few author/venue actions that cannot be inferred from the repository.

The numerical source of truth remains the audited phase documentation under `docs/`. If a number in a formatted document is edited manually, update the Markdown source and rerender it so the package does not diverge.

## Render

From the repository root:

```bash
pandoc paper/FINAL_MANUSCRIPT.md \
  --from=markdown+tex_math_dollars \
  --standalone \
  --resource-path=paper \
  --output=paper/FINAL_MANUSCRIPT.docx
```

The included PDF is only a readable review copy. Final PDF export should be repeated after selecting the target venue template; a generic rendering can misrepresent page count, margins, fonts, anonymous-review rules, and reference style.

## Evidence hierarchy

1. The frozen resubmission grid contains 15 paired seeds in every cell on Cora, CiteSeer, PubMed, and Flickr.
2. The statistically positive strong-baseline result is Flickr at both 70% and 90% retention.
3. Cora, CiteSeer, and PubMed are negative transfer evidence and must remain visible.
4. Connectivity repair is a graph-validity guarantee; its accuracy benefit over unrepaired search is significant only on Cora.
5. GASSIP and EGNAS are published unmatched context, not reproduced baselines.

Do not convert the Flickr result into a universal SOTA or general GA-superiority statement.
