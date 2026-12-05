import tokens from "@baggiponte/design/tokens.json" with { type: "json" };
import { type BundledTheme, bundledThemes } from "shiki";

// The Shiki themes for code, from the design tokens: posts (markdown.ts) and the slides theme
// (themes/slides/setup/shiki.ts) both use them. The JSON holds plain strings, so a name Shiki doesn't ship fails here.
const isShikiTheme = (name: string): name is BundledTheme => Object.hasOwn(bundledThemes, name);

function shikiTheme(name: string): BundledTheme {
  if (!isShikiTheme(name)) {
    throw new Error(`tokens.json names the code theme "${name}", which Shiki doesn't ship`);
  }
  return name;
}

export const codeThemes = { light: shikiTheme(tokens.code.light), dark: shikiTheme(tokens.code.dark) };
