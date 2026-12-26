"""Official AdaGLT against the primary repaired joint search. Rules: docs/ADAGLT_PROTOCOL.md

Refuses a dataset unless all 15 runs of both sides exist; prints no score before that.
"""

import json
import statistics as st
from pathlib import Path

import revision_study as rs

FOLDER = rs.ROOT / "results/journal_revision/adaglt"


def analyze(folder=FOLDER, outcomes=rs.OUTPUT, seeds=rs.SEEDS, names=("Cora", "CiteSeer")):
    tests, missing = [], []
    for name in names:
        files = [folder / f"{name.lower()}_seed{s}.json" for s in seeds]
        runs = [json.loads(f.read_text()) for f in files if f.exists()]
        ours = {r["seed"]: r["test"]["accuracy"] for r in map(json.loads, outcomes.open()) if r["dataset"] == name and r["kind"] == "search"
                and r["method"] == "full_repaired_joint:accuracy_first_300"}
        if len(runs) != len(seeds) or sorted(ours) != sorted(seeds):
            missing.append(name)
            continue
        failed = [r["arguments"]["seed"] for r in runs if r["status"] != "completed"]
        if failed:  # reported, never replaced by another seed
            tests.append({"dataset": name, "outcome": "not comparable", "seeds_without_a_mask": failed})
            continue
        assert all(r["test_reads"] == 1 and not r["official_files_modified"] for r in runs)
        theirs = [r["test_accuracy"] for r in runs]
        mine = [ours[s] for s in seeds]
        tests.append({"dataset": name, "ours_mean": st.mean(mine), "ours_sd": st.stdev(mine), "mean": st.mean(theirs), "sd": st.stdev(theirs),
                      "kept_percent": [st.mean(r["kept_percent_without_self_loops"][i] for r in runs) for i in range(2)],
                      "undirected_percent": st.mean(100 * r["undirected_edges_used"] / r["undirected_edges"] for r in runs), **rs.compare(mine, theirs)})
    if not tests:
        raise SystemExit("AdaGLT is not finished; no score shown")
    paired = [t for t in tests if "p" in t]
    for t, p in zip(paired, rs.holm([t["p"] for t in paired])):
        t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
    (folder / "analysis.json").write_text(json.dumps({"seeds": list(seeds), "tests": tests, "unfinished": missing}, indent=1))
    print(json.dumps(tests, indent=1), "unfinished:", missing)


if __name__ == "__main__":
    analyze()
