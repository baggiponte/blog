import assert from "node:assert/strict";
import { test } from "node:test";

import { problems } from "./pr-body.ts";

const attribution = '<!-- claude-projects-attribution: {"github_login":"baggiponte"} -->\n_Requested by **Luca**_\n\n';

test("accepts a description that opens with visuals", () => {
  assert.deepEqual(
    problems(`${attribution}![home, light](https://github.com/user-attachments/assets/1)\n\n## Review first`),
    [],
  );
  assert.deepEqual(problems("no-visuals: CI-only change\n\nSome text."), []);
});

test("refuses a description without visuals at the top", () => {
  assert.equal(problems(`${"words ".repeat(300)}\n![late](a.png)`).length, 1);
  assert.equal(problems("no-visuals:\n\ntext").length, 1);
});

test("refuses a designs considered section", () => {
  assert.equal(problems("![x](a.png)\n\n## Designs considered\n- A").length, 1);
});

test("refuses listed mechanical checks but not prose about tests", () => {
  assert.equal(problems("![x](a.png)\n\n- [x] `pnpm lint` passes\n- Tests: green").length, 1);
  assert.deepEqual(problems("![x](a.png)\n\n- The editor tests now cover pasted images"), []);
});
