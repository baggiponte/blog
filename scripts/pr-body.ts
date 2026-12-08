// Checks a pull request description against Luca's rules: visuals first, no "designs considered"
// section, no list of mechanical checks. CI runs it on every PR of blog, editor and brag.
import { pathToFileURL } from "node:url";

// How far into the description the visuals must start, after the attribution lines.
const VISUALS_WITHIN = 1200;

const VISUAL = [
  /!\[[^\]]*\]\(/, // Markdown image
  /<(img|video|picture)\b/i,
  /github\.com\/user-attachments\//,
  /\.(png|jpe?g|gif|webp|mp4|webm)\b/i,
  /claude\.ai\/(code\/)?artifact\//, // explainer or comparison page
  /^no-visuals:[ \t]*\S/im, // escape hatch, with a reason
];

const DESIGNS_CONSIDERED = /^#{1,6}\s.*\b(designs?|alternatives?|options?)\s+considered\b/im;

const CHECK_TOOL =
  /\b(lint|linting|typecheck|type-check|tsc|tests?|playwright|vitest|oxlint|oxfmt|biome|ruff|clippy|pre-commit|prek|ci)\b/i;
const CHECK_RESULT = /\b(pass(es|ed|ing)?|green|clean|ok|verde|passano)\b|✅/i;

// The attribution comment and "Requested by" line come before everything else.
function withoutAttribution(body: string): string {
  return body
    .split("\n")
    .filter(line => !line.startsWith("<!-- claude-projects-attribution") && !line.startsWith("_Requested by "))
    .join("\n")
    .trim();
}

export function problems(body: string): string[] {
  const text = withoutAttribution(body);
  const found: string[] = [];
  if (!VISUAL.some(pattern => pattern.test(text.slice(0, VISUALS_WITHIN)))) {
    found.push(
      "Open with visuals: screenshots, a demo or an artifact link before anything else (or a `no-visuals: <reason>` line).",
    );
  }
  if (DESIGNS_CONSIDERED.test(text)) {
    found.push('Drop the "designs considered" section: alternatives go in an explainer artifact, if anywhere.');
  }
  const checkLines = text
    .split("\n")
    .filter(line => /^\s*([-*]|\d+\.)\s/.test(line) && CHECK_TOOL.test(line) && CHECK_RESULT.test(line));
  if (checkLines.length > 0) {
    found.push(`Don't list mechanical checks, CI shows them: ${checkLines.map(line => line.trim()).join(" | ")}`);
  }
  return found;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const found = problems(process.env["PR_BODY"] ?? "");
  for (const problem of found) {
    console.log(`::error title=PR description::${problem}`);
  }
  process.exitCode = found.length > 0 ? 1 : 0;
}
