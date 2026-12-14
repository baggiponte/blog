#!/usr/bin/env bash
# Builds snapshot.tar.gz next to this script: the blog at 3c247d6 (the new checks, before any eval file) without the
# agent text under test. Prints its tree hash next to the one recorded when the eval was pre-registered.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
git -C "$(git -C "$here" rev-parse --show-toplevel)" archive 3c247d6 | tar -x -C "$tmp"
rm -f "$tmp/AGENTS.md" "$tmp/CLAUDE.md" "$tmp/.claude/skills/proofread/SKILL.md" "$tmp/src/plugins/README.md"
echo "tree hash: $(cd "$tmp" && find . -type f | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256)"
echo "expected:  $(cat "$here/snapshot.treehash")"
tar -czf "$here/snapshot.tar.gz" -C "$tmp" .
rm -rf "$tmp"
