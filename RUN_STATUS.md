# Journal revision run status

Updated 25 December 2026. Branch `journal-revision`, local only, not pushed.

| Step (instructions, section 13) | Status |
|---|---|
| 1. Revision branch and protocol | Done; protocol **proposed**, not frozen |
| 2. Flickr correction and tests | Done, `049bc97` |
| 3. Validation-only Flickr audit | Done, 12 of 12 runs |
| 4. Official UGS on Cora | Runs correctly; published test number not compared (needs approval) |
| 5. Official UGS on corrected Flickr | **Blocked:** dense code needs about 30 GB per matrix; sparse port proposed |
| 6. Runtime estimate | Done, planning estimate |
| 7-15. Tuning, freeze, full runs, manuscript | Not started; waiting for review |

Nothing is running. No test metric was computed in this audit.

Reports: `docs/JOURNAL_REVISION_PROTOCOL.md`, `docs/FLICKR_PREPROCESSING_AUDIT.md`,
`docs/OFFICIAL_UGS_REPRODUCTION.md`, `docs/JOURNAL_REVISION_RUNTIME.md`.

To resume an interrupted audit run, repeat its command. Finished runs are never
overwritten.
