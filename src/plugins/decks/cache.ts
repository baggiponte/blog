import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { cp, mkdir, readdir, readFile, rename, rm, stat } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";

export interface SlidevTooling {
  bin: string;
  slidevVersion: string;
  viteVersion: string;
}

export interface DeckCacheKeyOptions {
  root: string;
  slug: string;
  base: string;
  slidevVersion: string;
  viteVersion: string;
  nodeMajor?: string;
}

export interface BuildOrRestoreOptions {
  cacheRoot: string;
  slug: string;
  key: string;
  outDir: string;
  disabled: boolean;
  build: () => Promise<void>;
}

export type DeckCacheStatus = "hit" | "miss" | "bypassed";

const IGNORED_DIRS = new Set(["node_modules", ".build", "dist"]);
const HASH_LENGTH = 16;
const HASH_PATTERN = new RegExp(`^[0-9a-f]{${HASH_LENGTH}}$`);

let cachedTooling: SlidevTooling | undefined;

function readPackageVersion(packageJsonPath: string): string {
  const parsed: unknown = JSON.parse(readFileSync(packageJsonPath, "utf8"));
  if (typeof parsed === "object" && parsed !== null && "version" in parsed && typeof parsed.version === "string") {
    return parsed.version;
  }
  throw new Error(`${packageJsonPath}: missing string version field`);
}

// Resolve @slidev/cli directly so deck builds spawn Node instead of paying pnpm exec startup per deck.
export function resolveSlidevTooling(): SlidevTooling {
  if (cachedTooling !== undefined) {
    return cachedTooling;
  }
  const requireFromHere = createRequire(import.meta.url);
  const bin = requireFromHere.resolve("@slidev/cli/bin/slidev.mjs");
  const slidevPkg = requireFromHere.resolve("@slidev/cli/package.json");
  const requireFromSlidev = createRequire(slidevPkg);
  const vitePkg = requireFromSlidev.resolve("vite/package.json");
  cachedTooling = {
    bin,
    slidevVersion: readPackageVersion(slidevPkg),
    viteVersion: readPackageVersion(vitePkg),
  };
  return cachedTooling;
}

export function isDeckCacheDisabled(env: Record<string, string | undefined> = process.env): boolean {
  return env.NO_DECK_CACHE === "1" || env.BLOG_NO_DECK_CACHE === "1";
}

function isEnoent(error: unknown): boolean {
  return typeof error === "object" && error !== null && "code" in error && error.code === "ENOENT";
}

function isExistsError(error: unknown): boolean {
  if (typeof error !== "object" || error === null || !("code" in error)) {
    return false;
  }
  return error.code === "EEXIST" || error.code === "ENOTEMPTY" || error.code === "EPERM";
}

async function hashDirectory(hash: ReturnType<typeof createHash>, dir: string, prefix: string): Promise<void> {
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch (error) {
    if (isEnoent(error)) {
      return;
    }
    throw error;
  }
  const sorted = entries.toSorted((a, b) => a.name.localeCompare(b.name));
  for (const entry of sorted) {
    if (entry.isDirectory()) {
      if (IGNORED_DIRS.has(entry.name)) {
        continue;
      }
      await hashDirectory(hash, join(dir, entry.name), `${prefix}/${entry.name}`);
    } else if (entry.isFile()) {
      const rel = `${prefix}/${entry.name}`;
      const content = await readFile(join(dir, entry.name));
      hash.update(`F:${rel}\0${content.byteLength}\0`);
      hash.update(content);
      hash.update("\0");
    }
  }
}

async function hashOptionalFile(hash: ReturnType<typeof createHash>, filePath: string, label: string): Promise<void> {
  try {
    const content = await readFile(filePath);
    hash.update(`F:${label}\0${content.byteLength}\0`);
    hash.update(content);
    hash.update("\0");
  } catch (error) {
    if (!isEnoent(error)) {
      throw error;
    }
  }
}

export async function deckCacheKey(options: DeckCacheKeyOptions): Promise<string> {
  const nodeMajor = options.nodeMajor ?? process.versions.node.split(".")[0] ?? "";
  const hash = createHash("sha256");
  hash.update(
    `v1\0base:${options.base}\0slidev:${options.slidevVersion}\0vite:${options.viteVersion}\0node:${nodeMajor}\0`,
  );
  await hashDirectory(hash, join(options.root, "decks", options.slug), `decks/${options.slug}`);
  await hashDirectory(hash, join(options.root, "packages", "slides"), "packages/slides");
  await hashOptionalFile(hash, join(options.root, "packages", "design", "tokens.css"), "packages/design/tokens.css");
  return hash.digest("hex").slice(0, HASH_LENGTH);
}

async function dirExists(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory();
  } catch (error) {
    if (isEnoent(error)) {
      return false;
    }
    throw error;
  }
}

async function pruneStaleEntries(cacheRoot: string, slug: string, keepName: string): Promise<void> {
  const entries = await readdir(cacheRoot, { withFileTypes: true });
  const prefix = `${slug}-`;
  await Promise.all(
    entries
      .filter(entry => {
        if (!entry.isDirectory() || entry.name === keepName || !entry.name.startsWith(prefix)) {
          return false;
        }
        return HASH_PATTERN.test(entry.name.slice(prefix.length));
      })
      .map(entry => rm(join(cacheRoot, entry.name), { recursive: true, force: true })),
  );
}

export async function buildOrRestoreDeck(options: BuildOrRestoreOptions): Promise<DeckCacheStatus> {
  if (options.disabled) {
    await options.build();
    return "bypassed";
  }
  const entryName = `${options.slug}-${options.key}`;
  const entryDir = join(options.cacheRoot, entryName);
  if (await dirExists(entryDir)) {
    await cp(entryDir, options.outDir, { recursive: true });
    return "hit";
  }

  await options.build();

  await mkdir(options.cacheRoot, { recursive: true });
  const tempDir = join(options.cacheRoot, `.tmp-${entryName}-${process.pid}-${randomUUID()}`);
  try {
    await cp(options.outDir, tempDir, { recursive: true });
    try {
      await rename(tempDir, entryDir);
    } catch (error) {
      if (!isExistsError(error)) {
        throw error;
      }
    }
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
  await pruneStaleEntries(options.cacheRoot, options.slug, entryName);
  return "miss";
}
