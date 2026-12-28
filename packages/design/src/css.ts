import type { Colors, Tokens } from "./tokens.ts";

// The light colours and the fonts go on :root; the dark colours override them where a page is in dark mode. Sites
// set data-theme="dark" on <html> (the blog, Evidence); Slidev adds the dark class instead, so both selectors match.
const darkSelector = ':root[data-theme="dark"],\n:root.dark';

const declarations = (entries: [string, string][], prefix = ""): string =>
  entries.map(([name, value]) => `  --${prefix}${name}: ${value};\n`).join("");

const colors = (palette: Colors): [string, string][] => Object.entries(palette);

export function tokensCss(tokens: Tokens): string {
  return [
    "/* Generated from tokens.json by `node src/build.ts`: edit the JSON, not this file. */\n",
    ":root {\n",
    declarations(colors(tokens.color.light)),
    "\n",
    declarations(Object.entries(tokens.font)),
    "\n",
    declarations(Object.entries(tokens.space), "space-"),
    "\n",
    declarations(Object.entries(tokens.layout)),
    "\n",
    declarations(Object.entries(tokens.border), "border-"),
    "\n",
    declarations(Object.entries(tokens.radius), "radius-"),
    "\n",
    declarations(Object.entries(tokens.focus), "focus-"),
    declarations(Object.entries(tokens.target), "target-"),
    "\n",
    declarations(Object.entries(tokens.z), "z-"),
    "\n",
    declarations(Object.entries(tokens.motion)),
    "  color-scheme: light;\n",
    "}\n\n",
    `${darkSelector} {\n`,
    declarations(colors(tokens.color.dark)),
    "  color-scheme: dark;\n",
    "}\n",
  ].join("");
}
