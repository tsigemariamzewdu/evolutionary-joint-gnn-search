# Final Paper Package

This directory contains the submission-oriented synthesis of the completed experiments.

## Files

- `FINAL_MANUSCRIPT.md`: authoritative editable manuscript.
- `FINAL_MANUSCRIPT.docx`: generated review copy for word processors.
- `REVIEW_COPY.pdf`: generic A4 review rendering; it is not a venue template.
- `REVIEW_COPY.html`: browser-renderable source of the generic PDF.
- `figures/search_pipeline.svg`: editable method and leakage-boundary figure.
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

1. CiteSeer is the repeated unchanged confirmation with ten paired outer seeds.
2. Cora is development and ablation evidence.
3. PubMed is one-outer-seed feasibility evidence, not an independent confirmation.
4. GASSIP and EGNAS are published unmatched context, not reproduced baselines.

Do not collapse these four levels into a single leaderboard or general GA-superiority statement.
