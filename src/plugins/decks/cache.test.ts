import assert from "node:assert/strict";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { buildOrRestoreDeck, deckCacheKey, isDeckCacheDisabled } from "./cache.ts";

async function withTempDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), "decks-cache-test-"));
  try {
    await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test("deckCacheKey changes when a deck file, slides theme file, or tool version changes", async () => {
  await withTempDir(async root => {
    const deckDir = join(root, "decks", "sample");
    const themeDir = join(root, "packages", "slides");
    await mkdir(deckDir, { recursive: true });
    await mkdir(themeDir, { recursive: true });
    await writeFile(join(deckDir, "slides.md"), "# slide 1\n");
    await writeFile(join(themeDir, "style.css"), "body { color: black; }\n");

    const baseOpts = {
      root,
      slug: "sample",
      base: "/talks/sample/",
      slidevVersion: "53.0.0",
      viteVersion: "8.4.1",
      nodeMajor: "24",
    };

    const initial = await deckCacheKey(baseOpts);
    assert.equal(await deckCacheKey(baseOpts), initial);

    await writeFile(join(deckDir, "slides.md"), "# slide 1 edited\n");
    const afterDeckEdit = await deckCacheKey(baseOpts);
    assert.notEqual(afterDeckEdit, initial);

    await writeFile(join(themeDir, "style.css"), "body { color: navy; }\n");
    const afterThemeEdit = await deckCacheKey(baseOpts);
    assert.notEqual(afterThemeEdit, afterDeckEdit);

    const afterToolBump = await deckCacheKey({ ...baseOpts, slidevVersion: "53.1.0" });
    assert.notEqual(afterToolBump, afterThemeEdit);
  });
});

test("buildOrRestoreDeck restores cached output without rebuilding and prunes stale entries for that slug only", async () => {
  await withTempDir(async root => {
    const cacheRoot = join(root, "cache");
    const out1 = join(root, "dist1", "talks", "pymi");
    const out2 = join(root, "dist2", "talks", "pymi");
    const out3 = join(root, "dist3", "talks", "pymi");
    const otherDeckEntry = join(cacheRoot, "pymi-polars-aaaaaaaaaaaaaaaa");
    await mkdir(otherDeckEntry, { recursive: true });

    let builds = 0;
    const makeBuild = (outDir: string, marker: string) => async () => {
      builds += 1;
      await mkdir(outDir, { recursive: true });
      await writeFile(join(outDir, "index.html"), marker);
    };

    const first = await buildOrRestoreDeck({
      cacheRoot,
      slug: "pymi",
      key: "1111111111111111",
      outDir: out1,
      disabled: false,
      build: makeBuild(out1, "v1"),
    });
    assert.equal(first, "miss");
    assert.equal(builds, 1);

    const second = await buildOrRestoreDeck({
      cacheRoot,
      slug: "pymi",
      key: "1111111111111111",
      outDir: out2,
      disabled: false,
      build: makeBuild(out2, "should-not-run"),
    });
    assert.equal(second, "hit");
    assert.equal(builds, 1);
    assert.equal(await readFile(join(out2, "index.html"), "utf8"), "v1");

    const third = await buildOrRestoreDeck({
      cacheRoot,
      slug: "pymi",
      key: "2222222222222222",
      outDir: out3,
      disabled: false,
      build: makeBuild(out3, "v2"),
    });
    assert.equal(third, "miss");
    assert.equal(builds, 2);

    const entries = (await readdir(cacheRoot)).toSorted();
    assert.deepEqual(entries, ["pymi-2222222222222222", "pymi-polars-aaaaaaaaaaaaaaaa"]);
  });
});

test("NO_DECK_CACHE and BLOG_NO_DECK_CACHE bypass the deck cache", async () => {
  assert.equal(isDeckCacheDisabled({}), false);
  assert.equal(isDeckCacheDisabled({ NO_DECK_CACHE: "1" }), true);
  assert.equal(isDeckCacheDisabled({ BLOG_NO_DECK_CACHE: "1" }), true);

  await withTempDir(async root => {
    const cacheRoot = join(root, "cache");
    const outDir = join(root, "dist", "talks", "sample");
    let builds = 0;
    const status = await buildOrRestoreDeck({
      cacheRoot,
      slug: "sample",
      key: "3333333333333333",
      outDir,
      disabled: true,
      build: async () => {
        builds += 1;
        await mkdir(outDir, { recursive: true });
        await writeFile(join(outDir, "index.html"), "fresh");
      },
    });
    assert.equal(status, "bypassed");
    assert.equal(builds, 1);
    await assert.rejects(readdir(cacheRoot));
  });
});
