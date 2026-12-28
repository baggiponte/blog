import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, globSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

import { tokensCss } from "../packages/design/src/css.ts";
import type { Tokens } from "../packages/design/src/tokens.ts";
import baseTokens from "../packages/design/tokens.json" with { type: "json" };

const REPO_ROOT = resolve(import.meta.dirname, "..");
const EXPECTED_PACKED_FILES = ["README.md", "base.css", "fonts.css", "package.json", "tokens.css", "tokens.json"];
const COLOR_LITERAL = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\s*\(/;
const NONZERO_PX_RADIUS = /\bborder-radius\s*:\s*(?!0(?:\s*;|\s*$))[^;]*\b\d+px\b/i;

function walkFiles(dir: string, prefix = ""): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, rel));
    } else {
      results.push(rel);
    }
  }
  return results.toSorted();
}

function stripCssComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "");
}

test("@baggiponte/design packs cleanly with exact exports, MIT license, zero font binaries, and works for static & bundler consumers", async () => {
  const work = mkdtempSync(join(tmpdir(), "design-pack-"));
  try {
    execFileSync("pnpm", ["--filter", "@baggiponte/design", "pack", "--pack-destination", work], {
      cwd: REPO_ROOT,
      stdio: "pipe",
    });

    const tarballs = readdirSync(work).filter(name => name.endsWith(".tgz"));
    assert.equal(tarballs.length, 1, `expected one tarball in ${work}, found ${tarballs.join(", ")}`);
    const tarball = join(work, tarballs[0] ?? "");

    const extractDir = join(work, "extracted");
    execFileSync("mkdir", ["-p", extractDir]);
    execFileSync("tar", ["-xzf", tarball, "-C", extractDir]);

    const pkgDir = join(extractDir, "package");
    const packedFiles = walkFiles(pkgDir);
    assert.deepEqual(packedFiles, EXPECTED_PACKED_FILES);
    assert.equal(
      packedFiles.some(file => /\.(?:woff2?|ttf|otf)$/i.test(file)),
      false,
      "package must not bundle font binaries",
    );

    const unpackedBytes = packedFiles.reduce((sum, file) => sum + statSync(join(pkgDir, file)).size, 0);
    assert.ok(unpackedBytes < 15 * 1024, `expected unpacked size < 15 KB, got ${unpackedBytes} bytes`);

    const manifest: {
      name: string;
      version: string;
      license: string;
      exports: Record<string, string>;
      peerDependencies?: Record<string, string>;
      peerDependenciesMeta?: Record<string, { optional?: boolean }>;
    } = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));

    assert.equal(manifest.name, "@baggiponte/design");
    assert.equal(manifest.version, "0.1.0");
    assert.equal(manifest.license, "MIT");
    assert.deepEqual(Object.keys(manifest.exports).toSorted(), [
      "./base.css",
      "./fonts.css",
      "./tokens.css",
      "./tokens.json",
    ]);

    for (const target of Object.values(manifest.exports)) {
      assert.ok(statSync(join(pkgDir, target)).isFile(), `missing exported file ${target}`);
    }

    // Static-copy consumer (brag / plain Cloudflare Workers): copies tokens.css + optional base.css directly.
    const staticDir = join(work, "static-consumer");
    execFileSync("mkdir", ["-p", staticDir]);
    copyFileSync(join(pkgDir, "tokens.css"), join(staticDir, "tokens.css"));
    copyFileSync(join(pkgDir, "base.css"), join(staticDir, "base.css"));
    const staticTokens = readFileSync(join(staticDir, "tokens.css"), "utf8");
    const staticBase = readFileSync(join(staticDir, "base.css"), "utf8");
    assert.doesNotMatch(staticTokens, /@import\b/);
    assert.match(staticTokens, /:root\s*\{[\s\S]*--paper:/);
    assert.match(staticTokens, /:root\[data-theme="dark"\],\s*:root\.dark\s*\{/);
    assert.match(staticBase, /background:\s*var\(--paper\)/);

    // JSON/CSS import consumer (blog / moka / slides): imports tokens.json and resolves fonts.css.
    const imported: { default: Tokens } = await import(pathToFileURL(join(pkgDir, "tokens.json")).href, {
      with: { type: "json" },
    });
    assert.equal(tokensCss(imported.default), staticTokens);
    const fontsCss = readFileSync(join(pkgDir, "fonts.css"), "utf8");
    assert.match(fontsCss, /@import "@fontsource-variable\/instrument-sans";/);
    assert.match(fontsCss, /@import "@fontsource-variable\/bricolage-grotesque";/);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
});

test("single-source-of-truth token edits propagate to both blog and Slidev without hardcoded duplicates or escaping imports", () => {
  const mutated: Tokens = {
    ...baseTokens,
    color: {
      ...baseTokens.color,
      light: {
        ...baseTokens.color.light,
        accent: "#123456",
      },
    },
    radius: {
      ...baseTokens.radius,
      lg: "22px",
    },
    code: {
      ...baseTokens.code,
      light: "github-light",
    },
  };

  const generatedCss = tokensCss(mutated);
  assert.match(generatedCss, /--accent: #123456;/);
  assert.match(generatedCss, /--radius-lg: 22px;/);

  // Blog stylesheet consumes tokens.css and reads --accent and --radius-lg directly.
  const blogCss = readFileSync(join(REPO_ROOT, "src/styles/global.css"), "utf8");
  assert.match(blogCss, /@import "@baggiponte\/design\/tokens\.css";/);
  assert.match(blogCss, /var\(--accent\)/);
  assert.match(blogCss, /var\(--radius-lg\)/);

  // Slidev theme consumes tokens.css + fonts.css + tokens.json directly.
  const slidesCss = readFileSync(join(REPO_ROOT, "packages/slides/styles/index.css"), "utf8");
  assert.match(slidesCss, /@import "@baggiponte\/design\/tokens\.css";/);
  assert.match(slidesCss, /@import "@baggiponte\/design\/fonts\.css";/);
  assert.match(slidesCss, /var\(--accent\)/);
  assert.match(slidesCss, /var\(--radius-lg\)/);

  const shikiSetup = readFileSync(join(REPO_ROOT, "packages/slides/setup/shiki.ts"), "utf8");
  assert.match(shikiSetup, /@baggiponte\/design\/tokens\.json/);
  assert.match(shikiSetup, /tokens\.code/);

  // Zero hardcoded palette hexes or non-zero pixel radii in packages/slides/ CSS and example deck.
  const slidesCssStripped = stripCssComments(slidesCss);
  assert.doesNotMatch(slidesCssStripped, COLOR_LITERAL, "packages/slides/styles/index.css must not hardcode colours");
  assert.doesNotMatch(
    slidesCssStripped,
    NONZERO_PX_RADIUS,
    "packages/slides/styles/index.css must use radius tokens instead of pixel literals",
  );

  const exampleDeck = readFileSync(join(REPO_ROOT, "packages/slides/example/slides.md"), "utf8");
  assert.doesNotMatch(exampleDeck, COLOR_LITERAL, "packages/slides/example/slides.md must not hardcode colours");
  assert.doesNotMatch(
    exampleDeck,
    NONZERO_PX_RADIUS,
    "packages/slides/example/slides.md must use radius tokens instead of pixel literals",
  );

  // Zero relative imports escaping packages/slides/ into the blog monorepo.
  const slideSourceFiles = globSync(["packages/slides/**/*.{ts,vue}"], {
    cwd: REPO_ROOT,
    exclude: ["**/node_modules/**"],
  }).toSorted();
  assert.ok(slideSourceFiles.length > 0, "expected .ts/.vue files under packages/slides/");

  for (const relPath of slideSourceFiles) {
    const source = readFileSync(join(REPO_ROOT, relPath), "utf8");
    assert.doesNotMatch(
      source,
      /from\s+["'](?:\.\.\/)+src\//,
      `${relPath} must not import from the blog's root src/ directory`,
    );
  }
});
