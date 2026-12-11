// The shape of tokens.json. The CSS is generated from it; programs that can't read CSS (chart libraries, image
// renderers, Evidence's config) read the JSON directly.

export type Mode = "light" | "dark";

export interface Colors {
  paper: string;
  ink: string;
  muted: string;
  line: string;
  rule: string;
  accent: string;
  /** Text and icons on an accent fill. */
  "on-accent": string;
  mark: string;
  "code-bg": string;
  "code-line": string;
  "code-muted": string;
}

export interface Tokens {
  color: Record<Mode, Colors>;
  font: { sans: string; display: string; mono: string };
  /** Shiki theme names for code blocks, light and dark. */
  code: Record<Mode, string>;
}
