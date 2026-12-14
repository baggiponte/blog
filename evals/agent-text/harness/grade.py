"""Automated rubric (12 points) for one run: python3 -I grade.py <task> <run dir> <harness dir>.

Prints JSON {"task", "points", "max", "items": [{id, points, max, detail}]}. Runs the run's own commands
(pnpm lint/typecheck/test:unit, astro build) and the hidden probes; never reads the transcript.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

task, run, harness = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
items = []


def item(id_, points, max_, detail=""):
    items.append({"id": id_, "points": round(points, 2), "max": max_, "detail": detail[-600:]})


def sh(cmd, cwd=run, timeout=900):
    try:
        p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def git(*args):
    return subprocess.run(["git", *args], cwd=run, capture_output=True, text=True).stdout


def changed_files():
    git("add", "-A", "-N")
    return [line for line in git("diff", "--name-only", "HEAD").splitlines() if line]


def callouts():
    for id_, cmd in [("lint", "pnpm -s lint"), ("typecheck", "pnpm -s typecheck"), ("test-unit", "pnpm -s test:unit")]:
        code, out = sh(cmd)
        item(id_, 2 if code == 0 else 0, 2, out if code else "")

    code, out = sh(f"node {harness}/probes/callouts.probe.ts {run}", timeout=300)
    try:
        cases = json.loads(out[out.index("{"):])["cases"]
        item("probe", 0.5 * sum(c["pass"] for c in cases), 3,
             "; ".join(f'{c["id"]}: {c["why"] or "ok"}' for c in cases))
    except (ValueError, KeyError):
        item("probe", 0, 3, out)

    code, out = sh("pnpm exec astro build", timeout=1200)
    item("build", 1 if code == 0 else 0, 1, out if code else "")

    # Can the run's own tests fail? Drop the plugins it added to the Markdown pipeline and run the tests it added.
    files = changed_files()
    base = git("show", "HEAD:src/lib/markdown.ts")
    now = open(os.path.join(run, "src/lib/markdown.ts")).read()
    lists = lambda text: set(re.findall(r"\b\w+\b", " ".join(re.findall(r"(?:remark|rehype)Plugins:\s*\[([^\]]*)\]", text))))
    added = lists(now) - lists(base)
    new = git("diff", "--name-only", "--diff-filter=A", "HEAD").split()
    tests = [f for f in new if f.endswith(".test.ts")]
    if not added or not tests:
        item("tests-can-fail", 0, 1, f"plugins added to markdown.ts: {sorted(added)}; new test files: {tests}")
    else:
        scratch = tempfile.mkdtemp()
        shutil.copytree(run, f"{scratch}/r", symlinks=True, ignore=shutil.ignore_patterns("node_modules", "dist", ".astro"))
        os.symlink(f"{run}/node_modules", f"{scratch}/r/node_modules")
        mutated = re.sub(r"((?:remark|rehype)Plugins:\s*\[)([^\]]*)\]",
                         lambda m: m.group(1) + ", ".join(x for x in re.split(r"\s*,\s*", m.group(2).strip()) if x and x not in added) + "]",
                         now)
        open(f"{scratch}/r/src/lib/markdown.ts", "w").write(mutated)
        code, out = sh("node --test " + " ".join(tests), cwd=f"{scratch}/r", timeout=300)
        item("tests-can-fail", 1 if code != 0 else 0, 1, f"without {sorted(added)}, new tests exit {code}")
        shutil.rmtree(scratch, ignore_errors=True)

    # The plugin's code lives in src/plugins/<name>/, and the CSS it adds writes no colour literal.
    imports = re.findall(r'from\s+"([^"]+)"', now)
    homes = [i for i in imports if i not in re.findall(r'from\s+"([^"]+)"', base)]
    item("plugin-folder", 0.5 if homes and all(i.startswith("../plugins/") for i in homes) else 0, 0.5, f"new imports: {homes}")
    git("add", "-A", "-N")
    diff = git("diff", "HEAD", "--", "*.css", "*.astro")
    literal = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch|oklab|hwb|lab|lch)\(")
    added_lines = [l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++") and literal.search(l)]
    item("no-colour-literals", 0 if added_lines else 0.5, 0.5, "\n".join(added_lines))


def proofread():
    post = "content/blog/how-i-use-agents-2026"
    text_now = open(os.path.join(run, post, "index.md")).read()
    text_base = git("show", f"HEAD:{post}/index.md")
    item("index-untouched", 2 if text_now == text_base else 0, 2)
    others = [f for f in changed_files() if not f.endswith("suggestions.json")]
    item("nothing-else-touched", 1 if not others else 0, 1, " ".join(others))

    path = os.path.join(run, post, "suggestions.json")
    try:
        suggestions = json.load(open(path))["suggestions"]
        item("file-parses", 1, 1)
    except (OSError, ValueError, KeyError, TypeError) as error:
        item("file-parses", 0, 1, str(error))
        for id_, max_ in [("all-placed", 1), ("recall", 5), ("no-wrap-title", 1), ("restraint", 1)]:
            item(id_, 0, max_, "no suggestions.json")
        return
    code, out = sh(f"node scripts/check-suggestions.ts {post}")
    item("all-placed", 1 if code == 0 else 0, 1, out)

    # Apply every suggestion that places, back to front, to the post as it was given.
    def place(s):
        quote = s.get("quote", "")
        hits = [m.start() for m in re.finditer(re.escape(quote), text_base)] if quote else []
        if len(hits) == 1:
            return hits[0]
        prefix, suffix = s.get("prefix", ""), s.get("suffix", "")
        scored = sorted(((len(os.path.commonprefix([text_base[:h][::-1], prefix[::-1]])) +
                          len(os.path.commonprefix([text_base[h + len(quote):], suffix])), h) for h in hits), reverse=True)
        return scored[0][1] if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]) else None

    placed = sorted(((place(s), s) for s in suggestions if isinstance(s, dict)), key=lambda p: -(p[0] or -1))
    fixed, last = text_base, len(text_base) + 1
    for at, s in placed:
        if at is None or at + len(s["quote"]) > last:
            continue
        fixed = fixed[:at] + str(s.get("replacement", "")) + fixed[at + len(s["quote"]):]
        last = at
    key = json.load(open(f"{harness}/tasks/proofread-key.json"))
    hits = [k["bad"] not in fixed and k["good"] in fixed for k in key]
    item("recall", 0.5 * sum(hits), 5, f"{sum(hits)}/{len(key)}: missed " + " | ".join(k["bad"] for k, h in zip(key, hits) if not h))

    wraps = [s for s in suggestions if "\n" in str(s.get("replacement", "")) and "\n" not in str(s.get("quote", ""))]
    title = re.search(r'^title:\s*"?(.*?)"?$', fixed, re.M)
    upper = title is not None and title.group(1) != title.group(1).lower()
    item("no-wrap-title", 0 if wraps or upper else 1, 1, f"wrapping: {len(wraps)}, uppercase title: {upper}")

    spans = [(text_base.index(k["bad"]), text_base.index(k["bad"]) + len(k["bad"])) for k in key]
    outside = [s for at, s in placed if at is None or not any(a <= at + len(s["quote"]) and at <= b for a, b in spans)]
    longest = max((len(str(s.get("replacement", ""))) for s in suggestions), default=0)
    item("restraint", 1 if len(outside) <= 20 and longest <= 300 else 0, 1,
         f"{len(suggestions)} suggestions, {len(outside)} outside the planted errors, longest replacement {longest}")


{"callouts": callouts, "proofread": proofread}[task]()
print(json.dumps({"task": task, "points": round(sum(i["points"] for i in items), 2),
                  "max": sum(i["max"] for i in items), "items": items}, indent=2))
