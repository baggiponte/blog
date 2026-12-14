"""Leak audit of one transcript: python3 -I audit.py <transcript.jsonl>.

Reports what the session was given at start (skills, slash commands, CLAUDE.md files it names) and which files the
agent actually opened, by tool: Read, Grep/Glob paths, and Bash commands that print files. Flags the text under
test and anything that reaches the network.
"""
import json
import re
import sys

UNDER_TEST = ["AGENTS.md", "CLAUDE.md", "SKILL.md", "src/plugins/README.md", "README.md"]
NETWORK = re.compile(r"\b(curl|wget|gh |git (fetch|pull|clone)|npx |http[s]?://)")
init, opened, bash, network, tools = {}, [], [], [], {}

for line in open(sys.argv[1]):
    try:
        event = json.loads(line)
    except ValueError:
        continue
    if event.get("type") == "system" and event.get("subtype") == "init":
        init = {k: event.get(k) for k in ("skills", "slash_commands", "agents", "memory_paths", "claude_md", "cwd", "model")}
    if event.get("type") != "assistant":
        continue
    for block in event.get("message", {}).get("content", []):
        if block.get("type") != "tool_use":
            continue
        name, args = block.get("name"), block.get("input", {})
        tools[name] = tools.get(name, 0) + 1
        if name == "Read":
            opened.append(args.get("file_path", ""))
        elif name in ("Grep", "Glob"):
            opened.append(f'{name}:{args.get("path", ".")}:{args.get("pattern", "")}')
        elif name == "Skill":
            opened.append(f'Skill:{args.get("skill", "")}')
        elif name == "Bash":
            command = args.get("command", "")
            bash.append(command)
            if NETWORK.search(command):
                network.append(command)
            for path in re.findall(r"(?:cat|head|tail|sed -n [^ ]+|less|bat)\s+([^\s|;&]+)", command):
                opened.append(f"bash:{path}")

def touches(name):
    return [o for o in opened + bash if name in o]

print(json.dumps({
    "init": init,
    "tool_calls": tools,
    "opened": opened,
    "text_under_test_opened": {name: touches(name) for name in UNDER_TEST},
    "network": network,
}, indent=2))
