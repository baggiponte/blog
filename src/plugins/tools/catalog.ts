// The tools at /tools/, in the order the index lists them. Each one is a page in src/pages/tools/<slug>.astro with
// its script and styles in src/plugins/tools/<slug>/.
export interface Tool {
  slug: string;
  name: string;
  description: string;
}

export const tools: Tool[] = [
  {
    slug: "formatter",
    name: "formatter",
    description: "write a linkedin post with bold, italic and lists, then copy it as text linkedin keeps.",
  },
  {
    slug: "preferiresti",
    name: "preferiresti",
    description: "turn a would-you-rather dilemma into a 1080×1920 story with a gradient background.",
  },
  {
    slug: "workout",
    name: "workout",
    description: "build apple fitness .workout files from structured json in your browser.",
  },
];
