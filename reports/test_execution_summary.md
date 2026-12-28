# Pre-run verification results

Verified against base `1e1d2937c8ef730e63fc07b8cee7df02bc96c67d` with the extension and pre-run review changes applied. Local verification used Linux/WSL CPU, Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, PyTorch 2.6.0+cpu and PyG 2.8.1.

| Check | Observed result |
|---|---|
| `env -u PYTHONPATH .venv/bin/python -m pytest -q` | **164 passed, 0 failed, 0 skipped**. PyTorch emitted its existing sparse CSR beta warning in the arXiv matrix check. |
| CLI config validation and dry runs | 873 default entries, 240 full Cora minimum, 165 A, 990 B, 495 B15, 1,920 C, 128 validation timing entries and 26 synthetic jobs. |
| Synthetic execution and resume | 26 completed, followed by 26 verified skips on restart. |
| Record integrity and analysis | Runtime estimates accepted 13 verified synthetic method groups. The normal report used 26 verified records and the separate UGS-free profile used 24. PDF, SVG and numeric CSV figure generation passed. Synthetic-only final evidence export was rejected by design. The archive writer is tested separately with a temporary evidence fixture. |
| Baseline failure policy | Single-class UGS withholds the complete method group in the principal frontier, and the raw records remain available for diagnostics. The UGS-free profile writes a separate manifest and exclusion ledger without retraining. |
| Historical audit | Found 2,065 historical numeric outcomes, 1,170 incomplete sibling records, 42 development/smoke rows, and 5 unverified rows. Flagged 1,740 records for a potential duplicate key and reused zero historical rows as extension outcomes. Frozen published checksums matched. |
| Arithmetic and command checks | Verified the Cora sparse GCN MAC example, the 21/15 full/core statistical comparison counts per metric, and syntax of handoff Bash snippets. The documented real-training commands were validated through config/dry-run paths. |

Local execution was limited to inspection, dry runs, tests and synthetic fits. Official-reference training, real-dataset performance, runtime feasibility on the Mac, and final superiority or Pareto claims await the Mac measurements.
