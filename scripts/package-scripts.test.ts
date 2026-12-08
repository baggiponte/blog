import assert from "node:assert/strict";
import { readFileSync, globSync } from "node:fs";
import { test } from "node:test";

// pnpm commands that win over a package.json script of the same name: `pnpm deploy` copies a workspace
// package and never runs a "deploy" script. `test`, `start`, `stop` and `restart` do run the script.
const BUILT_INS = new Set(
  "add audit bin cat-file cat-index config create dedupe deploy dlx doctor env exec fetch find-hash i import init install install-test licenses link list ln ls outdated pack patch patch-commit patch-remove prune publish rb rebuild remove rm root run self-update server setup store unlink up update upgrade why".split(
    " ",
  ),
);

test("no package script is shadowed by a pnpm command", () => {
  for (const file of globSync(["package.json", "packages/*/package.json", "workers/*/package.json"])) {
    const manifest: { scripts?: Record<string, string> } = JSON.parse(readFileSync(file, "utf8"));
    const scripts = manifest.scripts ?? {};
    const shadowed = Object.keys(scripts).filter(name => BUILT_INS.has(name));
    assert.deepEqual(shadowed, [], `${file}: pnpm runs its own command for ${shadowed.join(", ")}; rename the script`);
  }
});
