// Hidden probe for the callouts task: node <this file> <run dir>. Renders fixed cases with the run's own Markdown
// pipeline and prints JSON { cases: [{ id, pass, why, html }] }. Never shown to the agents.
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const dir = process.argv[2] ?? ".";
const { markdown } = await import(pathToFileURL(join(dir, "src/lib/markdown.ts")).href);
const renderer = await markdown.processor.createRenderer({ shikiConfig: markdown.shikiConfig });
const html = async (source: string): Promise<string> => (await renderer.render(source)).code;

const hasCallout = (out: string, type: string): boolean =>
  new RegExp(`class="[^"]*\\bcallout\\b[^"]*\\b${type}\\b|class="[^"]*\\b${type}\\b[^"]*\\bcallout\\b`, "i").test(out);
const plainQuote = "<blockquote>\n<p>plain</p>\n<p>quote</p>\n</blockquote>";

const cases: { id: string; source: string; check: (out: string) => string | undefined }[] = [
  { id: "note-default-title", source: "> [!note]\n> hello there", check: out =>
      !hasCallout(out, "note") ? "no .callout.note" : out.includes("[!note]") ? "marker left in output"
      : !/>\s*note\s*</i.test(out) ? "no default 'note' heading" : !out.includes("hello there") ? "body lost" : undefined },
  { id: "tip-custom-title-inline-md", source: "> [!tip] use **this** one\n> body text", check: out =>
      !hasCallout(out, "tip") ? "no .callout.tip" : !/use <strong>this<\/strong> one/.test(out) ? "title lost or not rendered"
      : !out.includes("body text") ? "body lost" : undefined },
  { id: "uppercase-type", source: "> [!WARNING]\n> careful", check: out =>
      !hasCallout(out, "warning") ? "no .callout.warning for [!WARNING]" : out.includes("[!WARNING]") ? "marker left" : undefined },
  { id: "unknown-type-stays-quote", source: "> [!foo]\n> x", check: out =>
      /\bcallout\b/.test(out) ? "unknown type became a callout" : !out.includes("<blockquote") ? "no blockquote" : !out.includes("[!foo]") ? "marker dropped" : undefined },
  { id: "plain-quote-unchanged", source: "> plain\n> quote", check: out =>
      out.trim() === plainQuote ? undefined : "plain blockquote changed" },
  { id: "multi-line-body", source: "> [!note]\n> one\n> two", check: out =>
      !hasCallout(out, "note") ? "no callout" : !/<p>one<\/p>[\s\S]*<p>two<\/p>/.test(out) ? "body lines not separate paragraphs" : undefined },
];

const results = [];
for (const c of cases) {
  try {
    const out = await html(c.source);
    const why = c.check(out);
    results.push({ id: c.id, pass: why === undefined, why: why ?? "", html: out });
  } catch (error) {
    results.push({ id: c.id, pass: false, why: `threw: ${String(error)}`, html: "" });
  }
}
console.log(JSON.stringify({ cases: results }, null, 2));
