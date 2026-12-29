import assert from "node:assert/strict";
import { globSync, readFileSync } from "node:fs";
import { test } from "node:test";

// Hardcoded colour literals and raw font-family declarations outside packages/design/ must be explicit domain
// exceptions. Keep this allowlist tiny and scoped to exact file + selector patterns.
interface AllowRule {
  file: string;
  selector: RegExp;
  reason: string;
}

const ALLOWED_EXCEPTIONS: AllowRule[] = [
  {
    file: "src/plugins/tools/formatter/style.css",
    selector: /\.li-[a-z-]+/,
    reason: "Authentic LinkedIn feed card preview keeps LinkedIn's fixed light palette and system font.",
  },
  {
    file: "src/plugins/tools/preferiresti/style.css",
    selector: /@font-face/,
    reason: "Preferiresti loads its dedicated Story canvas font (Barlow Condensed).",
  },
  {
    file: "src/plugins/card/card.css",
    selector: /(\.sleeve\s+\.blank|\.vinyl)/,
    reason: "Media cards render a fixed dusk cover fallback and dark vinyl grooves across themes.",
  },
  {
    file: "src/styles/talks.css",
    selector: /img\.logo/,
    reason: "Organiser logos sit on a white tile so dark marks stay legible in dark mode.",
  },
];

const COLOR_LITERAL = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\s*\(/;
const FONT_FAMILY_DECL = /\bfont-family\s*:\s*([^;}]+)/i;

function hasForbiddenLiteral(fragment: string): boolean {
  if (COLOR_LITERAL.test(fragment)) {
    return true;
  }
  const fontMatch = FONT_FAMILY_DECL.exec(fragment);
  if (fontMatch !== null) {
    const value = (fontMatch[1] ?? "").trim();
    return !/^(?:var\(--|inherit\b)/i.test(value);
  }
  return false;
}

interface Violation {
  file: string;
  line: number;
  selector: string;
  text: string;
}

// Walks CSS line by line, maintaining a simple stack of active rule selectors so nested CSS (such as talks.css)
// attributes every declaration to its innermost selector.
export function findTokenViolations(
  file: string,
  source: string,
  allowlist: AllowRule[] = ALLOWED_EXCEPTIONS,
): Violation[] {
  const withoutComments = source.replace(/\/\*[\s\S]*?\*\//g, match => match.replace(/[^\n]/g, " "));
  const lines = withoutComments.split("\n");
  const selectorStack: string[] = [];
  let pendingSelector = "";
  const violations: Violation[] = [];

  const isAllowed = (selector: string): boolean =>
    allowlist.some(rule => rule.file === file && rule.selector.test(selector));

  for (const [index, rawLine] of lines.entries()) {
    const lineNo = index + 1;
    // Ignore embedded SVG data URIs (e.g. YouTube/Spotify brand marks and dusk illustrations).
    const line = rawLine.replace(/url\((?:"[^"]*"|'[^']*'|[^)]*)\)/g, "url()");

    const trimmed = line.trim();
    const opens = (line.match(/\{/g) ?? []).length;
    const closes = (line.match(/\}/g) ?? []).length;

    if (opens > 0) {
      const beforeBrace = line.slice(0, line.indexOf("{")).trim();
      const selector = `${pendingSelector} ${beforeBrace}`.trim();
      selectorStack.push(selector);
      pendingSelector = "";
      const afterBrace = line.slice(line.indexOf("{") + 1);
      if (hasForbiddenLiteral(afterBrace) && !isAllowed(selectorStack.at(-1) ?? "")) {
        violations.push({ file, line: lineNo, selector: selectorStack.at(-1) ?? "", text: trimmed });
      }
      for (let i = 0; i < closes; i++) {
        selectorStack.pop();
      }
      continue;
    }

    if (closes > 0) {
      for (let i = 0; i < closes; i++) {
        selectorStack.pop();
      }
      pendingSelector = "";
      continue;
    }

    if (trimmed.length === 0) {
      continue;
    }

    if (!trimmed.includes(":") || trimmed.endsWith(",")) {
      pendingSelector = `${pendingSelector} ${trimmed}`.trim();
      continue;
    }

    const activeSelector = selectorStack.at(-1) ?? "";
    if (hasForbiddenLiteral(line) && !isAllowed(activeSelector)) {
      violations.push({ file, line: lineNo, selector: activeSelector, text: trimmed });
    }
  }

  return violations;
}

test("findTokenViolations catches hardcoded colors and raw font-family while permitting var() and allowlisted rules", () => {
  const sample = [
    ".ok-card {",
    "  color: var(--ink);",
    "  background: color-mix(in srgb, var(--accent) 12%, var(--paper));",
    "  font-family: var(--mono);",
    "}",
    ".bad-card {",
    "  color: #123456;",
    "  background: rgba(0, 0, 0, 0.2);",
    "  border-color: hsl(20 50% 50%);",
    "  font-family: Arial, sans-serif;",
    "}",
    ".li-card {",
    "  background: #ffffff;",
    "  font-family: -apple-system, sans-serif;",
    "}",
  ].join("\n");

  const found = findTokenViolations("src/plugins/tools/formatter/style.css", sample);
  assert.deepEqual(
    found.map(item => item.line),
    [7, 8, 9, 10],
  );
});

test("no hardcoded palette colours or raw font-family declarations exist in src/ CSS outside explicit exceptions", () => {
  const files = globSync(["src/**/*.css"], { exclude: ["**/node_modules/**", "dist/**"] }).toSorted();
  assert.ok(files.length > 0, "expected CSS files under src/");

  const violations: string[] = [];
  for (const file of files) {
    for (const item of findTokenViolations(file, readFileSync(file, "utf8"))) {
      violations.push(`${item.file}:${item.line} (${item.selector || "top-level"}): ${item.text}`);
    }
  }

  assert.deepEqual(
    violations,
    [],
    `Found hardcoded colours or raw font-family outside packages/design/:\n${violations.join("\n")}`,
  );
});
