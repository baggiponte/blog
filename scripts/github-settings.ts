// Compares the GitHub settings of Luca's repos with scripts/github-settings.json, and applies them with --apply.
// Reading works anywhere `gh` is signed in; writing needs the Mac, because the cloud proxy refuses it.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export interface Ruleset {
  name: string;
  [key: string]: unknown;
}

export interface RepoSettings {
  repo: Record<string, boolean>;
  rulesets: Ruleset[];
}

export interface Actual {
  repo: Record<string, unknown>;
  rulesets: Ruleset[];
}

// Key order and GitHub's extra fields (ids, links, timestamps) don't count as drift.
function canonical(value: unknown): string {
  return JSON.stringify(value, (_key, inner: unknown) =>
    inner && typeof inner === "object" && !Array.isArray(inner)
      ? Object.fromEntries(Object.entries(inner).toSorted(([a], [b]) => a.localeCompare(b)))
      : inner,
  );
}

function pick(actual: Ruleset, wanted: Ruleset): Ruleset {
  return { ...Object.fromEntries(Object.keys(wanted).map(key => [key, actual[key]])), name: actual.name };
}

export function drift(desired: RepoSettings, actual: Actual): string[] {
  const found: string[] = [];
  for (const [key, value] of Object.entries(desired.repo)) {
    if (actual.repo[key] !== value) {
      found.push(`${key} is ${String(actual.repo[key])}, want ${String(value)}`);
    }
  }
  for (const wanted of desired.rulesets) {
    const current = actual.rulesets.find(ruleset => ruleset.name === wanted.name);
    if (!current) {
      found.push(`ruleset "${wanted.name}" is missing`);
    } else if (canonical(pick(current, wanted)) !== canonical(wanted)) {
      found.push(`ruleset "${wanted.name}" differs`);
    }
  }
  return found;
}

function gh(args: string[], input?: string): string {
  return execFileSync("gh", args, { encoding: "utf8", input }).trim();
}

function readActual(slug: string, desired: RepoSettings): Actual & { ids: Map<string, number> } {
  const repo: Record<string, unknown> = JSON.parse(gh(["api", `repos/${slug}`]));
  const ids = new Map<string, number>();
  const rulesets: Ruleset[] = [];
  if (desired.rulesets.length > 0) {
    const list: { id: number; name: string }[] = JSON.parse(gh(["api", `repos/${slug}/rulesets`]));
    for (const { id, name } of list) {
      ids.set(name, id);
      rulesets.push(JSON.parse(gh(["api", `repos/${slug}/rulesets/${id}`])));
    }
  }
  return { repo, rulesets, ids };
}

function apply(slug: string, desired: RepoSettings, ids: Map<string, number>): void {
  gh(["api", "-X", "PATCH", `repos/${slug}`, "--input", "-"], JSON.stringify(desired.repo));
  for (const ruleset of desired.rulesets) {
    const id = ids.get(ruleset.name);
    const path = id === undefined ? `repos/${slug}/rulesets` : `repos/${slug}/rulesets/${id}`;
    gh(["api", "-X", id === undefined ? "POST" : "PUT", path, "--input", "-"], JSON.stringify(ruleset));
  }
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const spec: Record<string, RepoSettings | string> = JSON.parse(readFileSync("scripts/github-settings.json", "utf8"));
  let drifted = false;
  for (const [slug, desired] of Object.entries(spec)) {
    if (typeof desired === "string") {
      continue;
    }
    const actual = readActual(slug, desired);
    const found = drift(desired, actual);
    if (found.length > 0 && process.argv.includes("--apply")) {
      apply(slug, desired, actual.ids);
      console.log(`${slug}: applied (${found.join("; ")})`);
    } else {
      drifted ||= found.length > 0;
      console.log(`${slug}: ${found.length > 0 ? found.join("; ") : "matches"}`);
    }
  }
  process.exitCode = drifted ? 1 : 0;
}
