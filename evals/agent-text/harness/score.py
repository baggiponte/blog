"""Unblinds and applies the pre-registered prune rule (PREREGISTRATION.md): python3 -I score.py <workdir>.

Score per run = automated points (max 12) + judge (max 8) = 20. Per task and condition: the median of the
replicates. A larger text set survives only if its median beats the smaller set's by at least 2 points.
"""
import json
import os
import statistics
import sys

work = sys.argv[1]
THRESHOLD = 2
runs = []
for line in open(os.path.join(work, "key.tsv")):
    id_, task, cond, rep = line.rstrip("\n").split("\t")
    folder = os.path.join(work, "runs", id_)
    load = lambda name: json.load(open(os.path.join(folder, name))) if os.path.exists(os.path.join(folder, name)) else {}
    auto, judge, audit = load("auto.json"), load("judge.json"), load("audit.json")
    total = None if auto.get("points") is None or judge.get("score") is None else auto["points"] + judge["score"]
    runs.append({"id": id_, "task": task, "condition": cond, "rep": int(rep), "auto": auto.get("points"),
                 "judge": judge.get("score"), "total": total, "items": auto.get("items", []),
                 "judge_reasons": judge.get("reasons", ""), "opened": audit.get("text_under_test_opened", {}),
                 "init": audit.get("init", {}), "network": audit.get("network", []),
                 "infra_failure": os.path.exists(os.path.join(folder, "agent-exit"))})

def median(task, cond):
    totals = [r["total"] for r in runs if r["task"] == task and r["condition"] == cond and r["total"] is not None]
    return statistics.median(totals) if totals else None

medians = {task: {cond: median(task, cond) for cond in "ABC"} for task in ("callouts", "proofread")}

def beats(task, big, small):
    m = medians[task]
    return m[big] is not None and m[small] is not None and m[big] - m[small] >= THRESHOLD

decisions = {
    # Rule 1: the prose only A has (restated or now enforced) is deleted unless A beats B on some task.
    "A-only prose (restates code or is now a check)": "keep the failing lines (or turn them into checks)"
        if any(beats(t, "A", "B") for t in medians) else "delete",
    # Rule 2: B's judgment text, task by task.
    "proofread skill": "keep" if beats("proofread", "B", "C") else "delete",
    "AGENTS.md judgment lines + src/plugins/README.md": "keep" if beats("callouts", "B", "C") else "delete",
}
print(json.dumps({"threshold": THRESHOLD, "medians": medians, "decisions": decisions, "runs": runs}, indent=2))
