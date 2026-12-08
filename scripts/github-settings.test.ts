import assert from "node:assert/strict";
import { test } from "node:test";

import { drift } from "./github-settings.ts";

const ruleset = { name: "main branch", enforcement: "active", rules: [{ type: "deletion" }] };
const desired = { repo: { allow_rebase_merge: false, delete_branch_on_merge: true }, rulesets: [ruleset] };

test("matching settings report no drift, whatever GitHub adds or reorders", () => {
  const actual = {
    repo: { delete_branch_on_merge: true, allow_rebase_merge: false, stargazers_count: 3 },
    rulesets: [{ id: 7, rules: [{ type: "deletion" }], enforcement: "active", name: "main branch" }],
  };
  assert.deepEqual(drift(desired, actual), []);
});

test("reports a changed merge setting and an edited or missing ruleset", () => {
  const edited = {
    repo: { allow_rebase_merge: true, delete_branch_on_merge: true },
    rulesets: [{ ...ruleset, enforcement: "disabled" }],
  };
  assert.deepEqual(drift(desired, edited), ["allow_rebase_merge is true, want false", 'ruleset "main branch" differs']);
  assert.deepEqual(drift(desired, { repo: desired.repo, rulesets: [] }), ['ruleset "main branch" is missing']);
});
