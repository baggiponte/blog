import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { checkDraft, createDraftBundle, dirForTitle, newPostMarkdown } from "./draft.ts";

const post = (fields: string): string => `---\n${fields}\n---\n\nbody\n`;

test("a new post is a draft in a folder named after its slugified title", () => {
  const input = { title: "Café: The Ground Up!", description: 'say "hi"', format: "tidbits" } as const;
  assert.equal(dirForTitle(input.title), "cafe-the-ground-up");
  assert.throws(() => dirForTitle(""), /at least one letter or digit/);
  assert.throws(() => dirForTitle("!!!"), /at least one letter or digit/);

  const markdown = newPostMarkdown(input, new Date("2026-05-05T10:00:00Z"));
  assert.equal(
    markdown,
    '---\ntitle: "café: the ground up!"\ndescription: "say \\"hi\\""\ndate: 2026-05-05\nformat: tidbits\ndraft: true\n---\n\n',
  );
  checkDraft(markdown);
});

test("a new notebook post names its export, and an invalid export path is refused", () => {
  const input = { title: "a notebook", description: "", format: "post", notebook: "analysis.md" } as const;
  const markdown = newPostMarkdown(input, new Date("2026-05-05T10:00:00Z"));
  assert.match(markdown, /\nformat: post\nnotebook: analysis\.md\ndraft: true\n/);
  checkDraft(markdown);
  assert.throws(() => checkDraft(newPostMarkdown({ ...input, notebook: "../x.md" }, new Date())), /notebook:/);
});

test("frontmatter the site couldn't build is refused, with the reason", () => {
  checkDraft(post('title: "a post"\ndescription: "about it"\ndate: 2026-11-10'));
  assert.throws(() => checkDraft(post('title: "unclosed\ndate: 2026-11-10')), { message: /isn't valid YAML/ });
  assert.throws(() => checkDraft(post('title: "A Post"\ndescription: ""\ndate: 2026-11-10')), {
    message: /^title: .*; description: /,
  });
  assert.throws(() => checkDraft(post('title: "x"\ndescription: "y"\ndraft: true')), { message: /^date: / });
});

test("createDraftBundle writes index.md and refuses an existing bundle directory", async t => {
  const root = await mkdtemp(join(tmpdir(), "blog-draft-"));
  t.after(() => rm(root, { recursive: true, force: true }));

  const markdown = newPostMarkdown(
    { title: "first draft", description: "", format: "post" },
    new Date("2026-05-05T10:00:00Z"),
  );
  await createDraftBundle(root, "first-draft", markdown);
  assert.equal(await readFile(join(root, "first-draft", "index.md"), "utf8"), markdown);
  await assert.rejects(createDraftBundle(root, "first-draft", markdown), /already exists/);
});
