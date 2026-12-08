import assert from "node:assert/strict";
import { test } from "node:test";

import { review } from "./guard.ts";

const bash = (command: string) => ({ tool_name: "Bash", tool_input: { command } });
const green = () => "green" as const;
const denied = (command: string, ci = green) => review(bash(command), ci) !== null;

test("refuses merging into a branch, also inside a chain", () => {
  assert.ok(denied("git merge origin/main"));
  assert.ok(denied("cd blog && git -C . merge --no-edit FETCH_HEAD"));
  assert.ok(!denied("git merge --ff-only origin/main"));
  assert.ok(!denied("git merge --abort"));
});

test("refuses a pull that could merge", () => {
  assert.ok(denied("git pull origin main"));
  assert.ok(!denied("git pull --rebase origin main"));
});

test("refuses skipping the prek hooks", () => {
  assert.ok(denied("git commit --no-verify -m wip"));
  assert.ok(!denied("git commit -m wip"));
});

test("lets a PR merge through only when CI is green", () => {
  const merge = "gh api -X PUT repos/baggiponte/blog/pulls/12/merge -f merge_method=squash";
  assert.ok(!denied(merge));
  assert.ok(denied(merge, () => "pending" as const));
  assert.ok(denied(merge, () => "red" as const));
  assert.ok(!denied("gh api repos/baggiponte/blog/pulls/12/merge", () => "red" as const));
});

const call = (code: string) => review({ tool_name: "mcp__cloudflare__execute", tool_input: { code } }, green);

test("refuses creating Workers through the Cloudflare API", () => {
  assert.ok(call('fetch(`/accounts/x/workers/scripts/brag`, { method: "PUT" })'));
  assert.ok(!call('fetch("/accounts/x/workers/scripts")'));
});
