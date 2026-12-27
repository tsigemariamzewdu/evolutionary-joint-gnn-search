"""Declared analysis of the edge-list port of official UGS. Rules: docs/UGS_SPARSE_PORT_PROTOCOL.md

python scripts/analyze_ugs_port.py PubMed     needs all 15 runs
python scripts/analyze_ugs_port.py Flickr     every finished run, no test
"""

import json
import statistics as st
import sys

import revision_study as rs

FOLDER = rs.ROOT / "results/journal_revision/ugs_port"
OURS = "full_repaired_joint:accuracy_first_300"


def main(name):
    runs = {}
    for path in sorted(FOLDER.glob(f"{name.lower()}_seed*.json")):
        r = json.loads(path.read_text())
        assert len(r["rounds"]) == 7 and r["test_metric_evaluations"] == 1 and not r["official_files_modified"] and r["seed"] not in runs
        runs[r["seed"]] = r["rounds"][-1]
    if not runs or (name == "PubMed" and sorted(runs) != list(rs.SEEDS)):
        raise SystemExit("Not finished; no score shown")
    accuracy = [100 * runs[s]["test_accuracy"] for s in sorted(runs)]
    share = [100 * max(r["validation"]["histogram"]) / sum(r["validation"]["histogram"]) for r in runs.values()]
    out = {"dataset": name, "seeds": sorted(runs), "accuracy": accuracy, "mean": st.mean(accuracy), "sd": st.stdev(accuracy) if len(runs) > 1 else 0.0,
           "edges_kept": st.mean(r["adjacency_kept_percent"] for r in runs.values()), "weights_kept": st.mean(r["weights_kept_percent"] for r in runs.values()),
           "largest_class_share": [min(share), max(share)]}
    if name == "PubMed":
        ours = {r["seed"]: r["test"]["accuracy"] for r in map(json.loads, rs.OUTPUT.open()) if r["dataset"] == name and r["kind"] == "search" and r["method"] == OURS}
        test = rs.compare([ours[s] for s in rs.SEEDS], accuracy)
        family = [t["p"] for t in json.loads(rs.OUTPUT.with_name("analysis_PubMed.json").read_text())["tests"] if t["family"] == "primary"]
        assert len(family) == 11
        test["holm_p"] = rs.holm(family + [test["p"]])[-1]
        test["outcome"] = "tie" if test["holm_p"] >= 0.05 else "win" if test["difference"] > 0 else "loss"
        out |= {"ours_mean": st.mean(ours.values()), "ours_sd": st.stdev(ours.values()), "test": test}
    (FOLDER / f"analysis_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


main(sys.argv[1])
