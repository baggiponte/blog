// House rules that used to be prose in AGENTS.md and that a program can check instead. Each check takes file
// contents and returns what breaks the rule, so the tests can feed it a bad example as well as the real repository.
// repo-rules.test.ts runs them over the repository on every `pnpm test:unit`.

export interface Violation {
  file: string;
  line: number;
  message: string;
}

// The lines of a post body, numbered as in the file, without frontmatter, code fences and their contents.
function proseLines(markdown: string): { line: number; text: string }[] {
  const lines = markdown.split("\n");
  const prose: { line: number; text: string }[] = [];
  let start = 0;
  if (lines[0] === "---") {
    const end = lines.indexOf("---", 1);
    start = end === -1 ? 0 : end + 1;
  }
  let fence: string | undefined;
  for (let n = start; n < lines.length; n++) {
    const text = lines[n] ?? "";
    const opener = /^\s*(`{3,}|~{3,})/.exec(text)?.[1];
    if (fence !== undefined) {
      if (opener !== undefined && opener.startsWith(fence)) {
        fence = undefined;
      }
      continue;
    }
    if (opener !== undefined) {
      fence = opener;
      continue;
    }
    prose.push({ line: n + 1, text });
  }
  return prose;
}

// Every line of a post is its own paragraph, so a hard-wrapped sentence shows up as a line that carries on the one
// before it: it starts in lowercase right under another line of text. Lists, quotes, headings, tables and HTML start
// with their own marker, so only plain text lines are looked at.
export function hardWrappedLines(file: string, markdown: string): Violation[] {
  const violations: Violation[] = [];
  let previous = "";
  for (const { line, text } of proseLines(markdown)) {
    if (previous.trim() !== "" && /^[a-z]/.test(text)) {
      violations.push({
        file,
        line,
        message: "carries on the line above: write one paragraph per line, never hard-wrap prose",
      });
    }
    previous = text;
  }
  return violations;
}

// A notebook post is a bundle with exactly one marimo .py; the generated Markdown that index.md names next to it.
export function notebookBundle(dir: string, files: string[], indexMd: string): Violation[] {
  const notebooks = files.filter(name => name.endsWith(".py"));
  const named = /^notebook:\s*["']?([^"'\s]+)["']?\s*$/m.exec(indexMd)?.[1];
  const violations: Violation[] = [];
  const at = (message: string): Violation => ({ file: `${dir}/index.md`, line: 1, message });
  if (notebooks.length > 1) {
    violations.push(at(`has ${notebooks.length} notebooks (${notebooks.join(", ")}): keep one .py per bundle`));
  }
  if (named === undefined) {
    if (notebooks.length > 0) {
      violations.push(at(`has ${notebooks.join(", ")} but no \`notebook:\` in its frontmatter`));
    }
    return violations;
  }
  const stem = named.replace(/\.md$/, "");
  if (!notebooks.includes(`${stem}.py`)) {
    violations.push(
      at(`names ${named}, but there is no ${stem}.py next to it: create notebooks with \`just notebook\``),
    );
  }
  if (!files.includes(named)) {
    violations.push(at(`names ${named}, which isn't there: run \`just marimo-export\``));
  }
  return violations;
}

// The token values a stylesheet or script must take from @baggiponte/design rather than copy: hex colours, and the
// font families named in the font stacks.
export interface TokenValues {
  colors: string[];
  fonts: string[];
}

interface DesignTokens {
  color: Record<string, Record<string, string>>;
  font: Record<string, string>;
}

const longHex = (hex: string): string =>
  hex.length === 4 ? hex.replace(/[0-9a-f]/gi, digit => digit + digit).toLowerCase() : hex.slice(0, 7).toLowerCase();

export function tokenValues(tokens: DesignTokens): TokenValues {
  const colors = Object.values(tokens.color)
    .flatMap(palette => Object.values(palette))
    .filter(value => value.startsWith("#"))
    .map(longHex);
  // Quoted family names only: the generic ones (system-ui, monospace, Menlo) are everybody's.
  const fonts = Object.values(tokens.font).flatMap(stack =>
    [...stack.matchAll(/"([^"]+)"/g)].map(match => match[1] ?? ""),
  );
  return { colors: [...new Set(colors)], fonts: [...new Set(fonts)] };
}

// A palette colour or a font family written out instead of taken from the design tokens (var(--accent), …).
export function copiedTokens(file: string, source: string, tokens: TokenValues): Violation[] {
  const violations: Violation[] = [];
  source.split("\n").forEach((text, n) => {
    for (const match of text.matchAll(/#[0-9a-fA-F]{3,8}\b/g)) {
      const hex = match[0];
      if ((hex.length === 4 || hex.length === 7 || hex.length === 9) && tokens.colors.includes(longHex(hex))) {
        violations.push({ file, line: n + 1, message: `${hex} is a design token: use its var(--…) instead` });
      }
    }
    for (const font of tokens.fonts) {
      if (text.includes(font)) {
        violations.push({
          file,
          line: n + 1,
          message: `"${font}" is a design token: use var(--sans/--display/--mono)`,
        });
      }
    }
  });
  return violations;
}

// `oxlint-disable…` silences a rule; the comment has to say why the rule doesn't apply, after ` -- `.
export function unexplainedDisables(file: string, source: string): Violation[] {
  const violations: Violation[] = [];
  source.split("\n").forEach((text, n) => {
    const directive = /oxlint-disable(?:-next-line|-line)?\b(.*)$/.exec(text);
    if (directive === null) {
      return;
    }
    const reason = /\s--\s+(\S.*)$/.exec(directive[1] ?? "")?.[1];
    if (reason === undefined) {
      violations.push({
        file,
        line: n + 1,
        message: "oxlint-disable without a reason: add ` -- why the rule doesn't apply`",
      });
    }
  });
  return violations;
}

// Titles are lowercase across the site.
export function uppercaseTitle(file: string, title: string): Violation[] {
  return title === title.toLowerCase() ? [] : [{ file, line: 1, message: `"${title}": titles are lowercase` }];
}
