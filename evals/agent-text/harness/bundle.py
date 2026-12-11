"""The blinded bundle a judge sees for one run: python3 -I bundle.py <task> <run dir> <harness dir>.

Only the change and what it renders: no run id, condition, transcript, branch, SHA, timing or automated score.
Agent text files are left out of the diff, so a change to them can't give the condition away.
"""
import os
import subprocess
import sys

task, run, harness = sys.argv[1], sys.argv[2], sys.argv[3]
hide = [":!pnpm-lock.yaml", ":!AGENTS.md", ":!CLAUDE.md", ":!.claude", ":!src/plugins/README.md", ":!dist", ":!.astro"]

def git(*args):
    return subprocess.run(["git", *args], cwd=run, capture_output=True, text=True).stdout

git("add", "-A", "-N")
diff = git("diff", "HEAD", "--", ".", *hide)
print(f"# change\n\n```diff\n{diff[:60000]}\n```\n")

if task == "callouts":
    probe = subprocess.run(["node", f"{harness}/probes/callouts.probe.ts", run], capture_output=True, text=True).stdout
    print("# what fixed Markdown inputs render to\n\n```json\n" + probe[:20000] + "\n```")
else:
    post = os.path.join(run, "content/blog/how-i-use-agents-2026")
    original = git("show", "HEAD:content/blog/how-i-use-agents-2026/index.md")
    print("# the post as given\n\n```markdown\n" + original + "\n```\n")
    path = os.path.join(post, "suggestions.json")
    suggestions = open(path).read() if os.path.exists(path) else "(no suggestions.json)"
    print("# suggestions.json (gitignored, so not in the diff)\n\n```json\n" + suggestions[:40000] + "\n```")
