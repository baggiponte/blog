import { z } from "astro/zod";

// Proofreading suggestions for a post: what a suggestion is, how it's read from suggestions.json, and how it finds
// its place in index.md. Claude writes suggestions.json next to index.md (.claude/skills/proofread/SKILL.md) and
// checks it with scripts/check-suggestions.ts; the standalone editor (baggiponte/editor) shows them inline.

// What kind of fix it is, so a reviewer can tell a typo from a matter of taste.
export const kinds = ["typo", "grammar", "style", "clarity", "fact"] as const;
export type Kind = (typeof kinds)[number];

// A suggestion names the text it changes by quoting it, never by line or offset: a quote still finds its place after
// the text around it moved, and is lost only when the quoted words themselves change. `prefix` and `suffix` are a few
// words around the quote, for when the same words appear more than once (the W3C TextQuoteSelector, Hypothesis).
const suggestionSchema = z.object({
  id: z.string().min(1),
  kind: z.enum(kinds),
  // Exactly as in index.md, Markdown included.
  quote: z.string().min(1),
  // What replaces the quote; empty to delete it.
  replacement: z.string(),
  // Why, in a sentence.
  note: z.string().optional(),
  prefix: z.string().optional(),
  suffix: z.string().optional(),
});
export type Suggestion = z.infer<typeof suggestionSchema>;

const fileSchema = z.object({
  suggestions: z.array(suggestionSchema).refine(list => new Set(list.map(s => s.id)).size === list.length, {
    message: "two suggestions have the same id",
  }),
});

// The suggestions in a suggestions.json, or an error saying what's wrong with it.
export function parseSuggestions(input: unknown): Suggestion[] {
  const result = fileSchema.safeParse(input);
  if (!result.success) {
    const issues = result.error.issues.map(issue => `${issue.path.join(".") || "file"}: ${issue.message}`);
    throw new Error(`suggestions.json: ${issues.join("; ")}`);
  }
  return result.data.suggestions;
}

// Where a suggestion goes in a text: the quote's range, or why it has none. "missing": the quoted words aren't in the
// text any more. "ambiguous": they appear more than once and the context doesn't tell which.
export type Placement = { found: true; from: number; to: number } | { found: false; why: "missing" | "ambiguous" };

const sharedEnd = (a: string, b: string): number => {
  let n = 0;
  while (n < a.length && n < b.length && a.at(-1 - n) === b.at(-1 - n)) {
    n++;
  }
  return n;
};
const sharedStart = (a: string, b: string): number => {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) {
    n++;
  }
  return n;
};

// Every place the quote appears, scored by how much of the prefix and suffix match around it; the best one wins, and
// a tie is ambiguous rather than a guess.
export function place(text: string, { quote, prefix = "", suffix = "" }: Suggestion): Placement {
  const scored: { from: number; score: number }[] = [];
  for (let at = text.indexOf(quote); at !== -1; at = text.indexOf(quote, at + 1)) {
    const before = text.slice(Math.max(0, at - prefix.length), at);
    const after = text.slice(at + quote.length, at + quote.length + suffix.length);
    scored.push({ from: at, score: sharedEnd(before, prefix) + sharedStart(after, suffix) });
  }
  const [best, second] = scored.toSorted((a, b) => b.score - a.score);
  if (best === undefined) {
    return { found: false, why: "missing" };
  }
  if (second !== undefined && second.score === best.score) {
    return { found: false, why: "ambiguous" };
  }
  return { found: true, from: best.from, to: best.from + quote.length };
}
