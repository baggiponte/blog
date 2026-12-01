import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { parseFrontmatter } from "@astrojs/markdown-remark";
import type { z } from "astro/zod";

import { type formatSchema, postSchema } from "./post-schema.ts";
import { slugify } from "./slugs.ts";

// Draft bundle helpers shared by scripts/new-post.ts (`just new`, `just tidbit`, `just notebook`).

export type Format = z.infer<typeof formatSchema>;

export interface DraftInput {
  title: string;
  description: string;
  format: Format;
  notebook?: string | undefined;
}

// The folder a new post goes in: its title, slugified.
export function dirForTitle(title: string): string {
  const dir = slugify(title);
  if (dir === "") {
    throw new Error("the title needs at least one letter or digit");
  }
  return dir;
}

// The index.md `just new`, `just tidbit` and `just notebook` write. A notebook post names its marimo export,
// "<name>.md", which becomes the body.
export function newPostMarkdown({ title, description, format, notebook }: DraftInput, date: Date): string {
  return [
    "---",
    `title: ${JSON.stringify(title.toLowerCase())}`,
    `description: ${JSON.stringify(description)}`,
    `date: ${date.toISOString().slice(0, 10)}`,
    `format: ${format}`,
    ...(notebook === undefined ? [] : [`notebook: ${notebook}`]),
    "draft: true",
    "---",
    "",
    "",
  ].join("\n");
}

// The frontmatter as YAML data, parsed the way Astro parses it.
function frontmatterOf(markdown: string): Record<string, unknown> {
  try {
    return parseFrontmatter(markdown).frontmatter;
  } catch (error) {
    const reason = error instanceof Error ? (error.message.split("\n")[0] ?? "").replace(/:$/, "") : String(error);
    throw new Error(`the frontmatter isn't valid YAML: ${reason}`, { cause: error });
  }
}

// Refuses an index.md the site couldn't build: the same schema as the content collection (src/content.config.ts).
// Drafts are let through with a capitalised title or no description, as the schema allows.
export function checkDraft(markdown: string): void {
  const result = postSchema.safeParse(frontmatterOf(markdown));
  if (!result.success) {
    const issues = result.error.issues.map(issue => `${issue.path.join(".") || "frontmatter"}: ${issue.message}`);
    throw new Error(issues.join("; "));
  }
}

// Makes <blogDir>/<dir>/index.md; refuses if the bundle folder already exists.
export async function createDraftBundle(blogDir: string, dir: string, markdown: string): Promise<void> {
  const bundle = join(blogDir, dir);
  try {
    await mkdir(bundle);
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "EEXIST") {
      throw new Error(`${bundle} already exists`, { cause: error });
    }
    throw error;
  }
  await writeFile(join(bundle, "index.md"), markdown);
}
