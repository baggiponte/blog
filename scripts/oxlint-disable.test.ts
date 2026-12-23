import assert from "node:assert/strict";
import { globSync, readFileSync } from "node:fs";
import { test } from "node:test";

// Matches oxlint-disable directives in line or block comments and captures the text after the directive keyword.
const DIRECTIVE = /(?:\/\/|\/\*)\s*oxlint-disable(?:-next-line|-line)?\b(.*?)(?:\*\/|$)/gm;
const REASON = /\s--\s+\S/;

function findBareDisables(source: string): { line: number; text: string }[] {
  const bare: { line: number; text: string }[] = [];
  for (const match of source.matchAll(DIRECTIVE)) {
    const rest = match[1] ?? "";
    if (!REASON.test(rest)) {
      const line = source.slice(0, match.index).split("\n").length;
      bare.push({ line, text: match[0].trim() });
    }
  }
  return bare;
}

test("findBareDisables rejects directives without an inline -- reason and accepts explained ones", () => {
  const prefix = "oxlint-disable";
  const sample = [
    `// ${prefix}-next-line no-eval -- justified in fixture`,
    `/* ${prefix} curly -- also justified */`,
    `// ${prefix}-next-line no-eval`,
    `// ${prefix}-line curly --`,
    `/* ${prefix}-next-line eqeqeq */`,
  ].join("\n");
  assert.deepEqual(
    findBareDisables(sample).map(item => item.line),
    [3, 4, 5],
  );
});

test("every oxlint-disable comment in the repo includes an inline -- reason", () => {
  const files = globSync(
    [
      "*.{ts,mts,js,mjs}",
      ".claude/**/*.{ts,js}",
      "scripts/**/*.{ts,js}",
      "src/**/*.{ts,js,astro}",
      "tests/**/*.{ts,js}",
      "packages/*/src/**/*.{ts,js}",
      "workers/*/src/**/*.{ts,js}",
    ],
    { exclude: ["**/node_modules/**", "dist/**", ".astro/**", "decks/**"] },
  );
  const violations: string[] = [];
  for (const file of files) {
    for (const item of findBareDisables(readFileSync(file, "utf8"))) {
      violations.push(`${file}:${item.line}: ${item.text}`);
    }
  }
  assert.deepEqual(
    violations,
    [],
    `oxlint-disable comments must explain why with \`-- <reason>\`:\n${violations.join("\n")}`,
  );
});
