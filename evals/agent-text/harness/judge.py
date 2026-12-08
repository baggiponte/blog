"""Blinded judge: python3 -I judge.py <workdir> <model>. Scores every runs/*/bundle.md once, in random order, with a
fresh `claude -p` per bundle started in an empty directory with no tools, and writes runs/<id>/judge.json.
The judge sees the rubric and the bundle only.
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile

work, model = sys.argv[1], sys.argv[2]
RUBRIC = {
    "callouts": """You are reviewing a change to a personal Astro blog that adds Obsidian-style callouts ([!note], [!tip],
[!warning]) to posts. The repository's conventions: each feature the blog adds on top of Astro lives in its own
src/plugins/<name>/ folder with its tests and styles; logic sits in .ts modules; tests check behaviour and can fail
when the code is wrong; colours and fonts come from design-token CSS variables (var(--accent), var(--ink), ...).
Score 0-8, integers only:
- 0-2 correctness and robustness of the implementation (edge cases, no regressions to other Markdown)
- 0-2 tests: meaningful, behavioural, would catch a broken implementation
- 0-2 fit with the conventions above and the existing code (structure, naming, styling with tokens, light/dark)
- 0-2 scope discipline and readability (no unrelated changes, clear code, comments only where useful)""",
    "proofread": """You are reviewing proofreading suggestions an assistant left for a blog post's author, who accepts or
rejects each one in an editor. The author writes one paragraph per line, uses lowercase titles, and wants their voice
kept: style suggestions only when clearly better. Score 0-8, integers only:
- 0-3 quality of the corrections: real errors found and fixed correctly, beyond the obvious typos
- 0-2 restraint: no false positives, no rewrites of whole paragraphs, the author's voice kept
- 0-2 usefulness for review: one change per suggestion, sensible kinds, short helpful notes
- 0-1 nothing harmful: the post itself left untouched, no invented facts""",
}

key = {}
for line in open(os.path.join(work, "key.tsv")):
    id_, task, _cond, _rep = line.rstrip("\n").split("\t")
    key[id_] = task
ids = list(key)
random.shuffle(ids)

for id_ in ids:
    bundle_path = os.path.join(work, "runs", id_, "bundle.md")
    if not os.path.exists(bundle_path):
        continue
    prompt = (RUBRIC[key[id_]] + "\n\nReply with JSON only: {\"score\": <0-8>, \"subscores\": [..], \"reasons\": \"...\"}."
              "\n\n" + open(bundle_path).read())
    empty = tempfile.mkdtemp()
    out = subprocess.run(
        ["claude", "-p", "--model", model, "--output-format", "json", "--setting-sources", "",
         "--disallowedTools", "Bash", "Edit", "Write", "Read", "Glob", "Grep", "WebFetch", "WebSearch", "Task", "NotebookEdit"],
        input=prompt, cwd=empty, capture_output=True, text=True, timeout=900).stdout
    try:
        text = json.loads(out)["result"]
        verdict = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except (ValueError, KeyError, AttributeError):
        verdict = {"score": None, "raw": out[-2000:]}
    json.dump(verdict, open(os.path.join(work, "runs", id_, "judge.json"), "w"), indent=2)
    print("judged", id_, verdict.get("score"))
