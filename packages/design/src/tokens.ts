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
  mark: string;
  "code-bg": string;
  "code-line": string;
  "code-muted": string;
  "on-accent": string;
  ok: string;
  danger: string;
  backdrop: string;
  "shadow-sm": string;
  "shadow-md": string;
  "shadow-lg": string;
}

export interface SpaceScale {
  "1": string;
  "2": string;
  "3": string;
  "4": string;
  "5": string;
  "6": string;
  "8": string;
  "10": string;
  "12": string;
  "14": string;
  "16": string;
  "20": string;
  "24": string;
}

export interface LayoutTokens {
  "container-max": string;
  "container-reading": string;
  "gutter-desktop": string;
  "gutter-mobile": string;
}

export interface BorderTokens {
  width: string;
  "width-strong": string;
}

export interface RadiusTokens {
  sm: string;
  md: string;
  lg: string;
  pill: string;
}

export interface FocusTokens {
  width: string;
  offset: string;
}

export interface TargetTokens {
  min: string;
  compact: string;
}

export interface ZTokens {
  base: string;
  sticky: string;
  dropdown: string;
  skip: string;
  modal: string;
  toast: string;
}

export interface MotionTokens {
  "ease-out": string;
  "duration-fast": string;
  "duration-base": string;
}

export interface Tokens {
  color: Record<Mode, Colors>;
  font: { sans: string; display: string; mono: string };
  space: SpaceScale;
  layout: LayoutTokens;
  border: BorderTokens;
  radius: RadiusTokens;
  focus: FocusTokens;
  target: TargetTokens;
  z: ZTokens;
  motion: MotionTokens;
  /** Shiki theme names for code blocks, light and dark. */
  code: Record<Mode, string>;
}
