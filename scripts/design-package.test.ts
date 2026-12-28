import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  globSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

import { tokensCss } from "../packages/design/src/css.ts";
import type { Tokens } from "../packages/design/src/tokens.ts";
import baseTokens from "../packages/design/tokens.json" with { type: "json" };

const REPO_ROOT = resolve(import.meta.dirname, "..");
const EXPECTED_PACKED_FILES = ["README.md", "base.css", "fonts.css", "package.json", "tokens.css", "tokens.json"];
const EXPECTED_EXPORTS = ["./base.css", "./fonts.css", "./tokens.css", "./tokens.json"];
const COLOR_LITERAL = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\s*\(/;
const NONZERO_PX_RADIUS = /\bborder-radius\s*:\s*(?!0(?:\s*;|\s*$))[^;]*\b\d+px\b/i;

interface DesignPackageManifest {
  name: string;
  version: string;
  license: string;
  exports: Record<string, string>;
  peerDependencies?: Record<string, string>;
  peerDependenciesMeta?: Record<string, { optional?: boolean }>;
}

interface ConsumerProbeResult {
  resolved: Record<string, string>;
  paperLight: string;
  codeLight: string;
  importedTokens: Tokens;
  unexportedErrorCode: string;
}

interface ViteAssetChunk {
  type: string;
  fileName: string;
  source?: string | Uint8Array;
}

interface ViteBuildOutput {
  output: ViteAssetChunk[];
}

interface ViteBuildOptions {
  root: string;
  configFile: boolean;
  logLevel: "silent";
  build: {
    write: boolean;
    minify: boolean;
    rollupOptions: {
      input: string;
    };
  };
}

interface ViteModule {
  build: (options: ViteBuildOptions) => Promise<ViteBuildOutput | ViteBuildOutput[]>;
}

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

function isViteModule(value: unknown): value is ViteModule {
  return typeof value === "object" && value !== null && "build" in value && typeof value.build === "function";
}

async function loadVite(): Promise<ViteModule> {
  const astroRequire = createRequire(import.meta.resolve("astro"));
  const viteEntry = astroRequire.resolve("vite");
  const loaded: unknown = await import(pathToFileURL(viteEntry).href);
  assert.ok(isViteModule(loaded), `expected vite build() export from ${viteEntry}`);
  return loaded;
}

test("@baggiponte/design packs cleanly and works in an isolated out-of-monorepo consumer install", async () => {
  const sourceManifest: DesignPackageManifest = JSON.parse(
    readFileSync(join(REPO_ROOT, "packages/design/package.json"), "utf8"),
  );
  const work = mkdtempSync(join(tmpdir(), "design-pack-"));
  try {
    execFileSync("pnpm", ["--filter", "@baggiponte/design", "pack", "--pack-destination", work], {
      cwd: REPO_ROOT,
      stdio: "pipe",
    });

    const tarballs = readdirSync(work).filter(name => name.endsWith(".tgz"));
    assert.equal(tarballs.length, 1, `expected one tarball in ${work}, found ${tarballs.join(", ")}`);
    const tarballName = tarballs.at(0);
    assert.ok(tarballName, "expected packed tarball filename");
    const tarball = join(work, tarballName);

    // Inspect exact tarball contents, size budget, license, and dynamic manifest version.
    const extractDir = join(work, "extracted");
    mkdirSync(extractDir, { recursive: true });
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

    const manifest: DesignPackageManifest = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
    assert.equal(manifest.name, "@baggiponte/design");
    assert.equal(manifest.version, sourceManifest.version);
    assert.equal(manifest.license, "MIT");
    assert.deepEqual(Object.keys(manifest.exports).toSorted(), EXPECTED_EXPORTS);

    for (const target of Object.values(manifest.exports)) {
      assert.ok(statSync(join(pkgDir, target)).isFile(), `missing exported file ${target}`);
    }

    // Create a clean isolated consumer directory completely outside the monorepo and install the tarball offline.
    const consumerDir = join(work, "consumer");
    mkdirSync(consumerDir, { recursive: true });
    writeFileSync(
      join(consumerDir, "package.json"),
      JSON.stringify({ name: "design-consumer-fixture", private: true, type: "module" }, null, 2),
    );

    execFileSync(
      "npm",
      ["install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund", "--no-package-lock", tarball],
      {
        cwd: consumerDir,
        stdio: "pipe",
      },
    );

    // Probe real bare-specifier resolution and ESM JSON import from a child Node process inside the consumer dir.
    const probeScript = [
      'import { createRequire } from "node:module";',
      "const req = createRequire(import.meta.url);",
      "const specifiers = [",
      '  "@baggiponte/design/tokens.css",',
      '  "@baggiponte/design/tokens.json",',
      '  "@baggiponte/design/base.css",',
      '  "@baggiponte/design/fonts.css",',
      "];",
      "const resolved = Object.fromEntries(specifiers.map(spec => [spec, req.resolve(spec)]));",
      'const mod = await import("@baggiponte/design/tokens.json", { with: { type: "json" } });',
      'let unexportedErrorCode = "";',
      "try {",
      '  req.resolve("@baggiponte/design/src/css.ts");',
      "} catch (err) {",
      '  unexportedErrorCode = typeof err === "object" && err !== null && "code" in err ? String(err.code) : "";',
      "}",
      "console.log(JSON.stringify({",
      "  resolved,",
      "  paperLight: mod.default.color.light.paper,",
      "  codeLight: mod.default.code.light,",
      "  importedTokens: mod.default,",
      "  unexportedErrorCode,",
      "}));",
    ].join("\n");

    const cleanEnv: NodeJS.ProcessEnv = { ...process.env };
    delete cleanEnv.NODE_PATH;

    const probeStdout = execFileSync(process.execPath, ["--input-type=module", "-e", probeScript], {
      cwd: consumerDir,
      env: cleanEnv,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });

    const probe: ConsumerProbeResult = JSON.parse(probeStdout);
    const realConsumerDir = realpathSync(consumerDir);
    const expectedPkgRoot = join(realConsumerDir, "node_modules", "@baggiponte", "design");

    for (const exportSubpath of EXPECTED_EXPORTS) {
      const bareSpec = `@baggiponte/design/${exportSubpath.slice(2)}`;
      const resolvedPath = probe.resolved[bareSpec];
      assert.ok(resolvedPath, `expected bare specifier ${bareSpec} to resolve`);
      assert.equal(
        realpathSync(resolvedPath),
        join(expectedPkgRoot, exportSubpath.slice(2)),
        `expected ${bareSpec} to resolve inside the isolated consumer node_modules`,
      );
    }

    assert.equal(probe.paperLight, baseTokens.color.light.paper);
    assert.equal(probe.codeLight, baseTokens.code.light);
    assert.equal(probe.unexportedErrorCode, "ERR_PACKAGE_PATH_NOT_EXPORTED");

    const installedTokensCss = readFileSync(join(expectedPkgRoot, "tokens.css"), "utf8");
    const installedBaseCss = readFileSync(join(expectedPkgRoot, "base.css"), "utf8");
    const installedFontsCss = readFileSync(join(expectedPkgRoot, "fonts.css"), "utf8");
    assert.equal(tokensCss(probe.importedTokens), installedTokensCss);
    assert.doesNotMatch(installedTokensCss, /@import\b/);
    assert.match(installedTokensCss, /:root\s*\{[\s\S]*--paper:/);
    assert.match(installedTokensCss, /:root\[data-theme="dark"\],\s*:root\.dark\s*\{/);
    assert.match(installedBaseCss, /background:\s*var\(--paper\)/);
    assert.match(installedFontsCss, /@import "@fontsource-variable\/instrument-sans";/);
    assert.match(installedFontsCss, /@import "@fontsource-variable\/bricolage-grotesque";/);

    // Bundle a minimal CSS entry in the isolated consumer with Vite and assert resolved output.
    const entryCssPath = join(consumerDir, "entry.css");
    writeFileSync(
      entryCssPath,
      [
        '@import "@baggiponte/design/tokens.css";',
        '@import "@baggiponte/design/base.css";',
        ".demo { color: var(--ink); background: var(--paper); }",
      ].join("\n"),
    );

    const vite = await loadVite();
    const buildResult = await vite.build({
      root: consumerDir,
      configFile: false,
      logLevel: "silent",
      build: {
        write: false,
        minify: false,
        rollupOptions: {
          input: entryCssPath,
        },
      },
    });

    const outputs = Array.isArray(buildResult) ? buildResult : [buildResult];
    const cssAsset = outputs
      .flatMap(bundle => bundle.output)
      .find(chunk => chunk.type === "asset" && chunk.fileName.endsWith(".css"));
    assert.ok(cssAsset, "expected Vite build to emit a CSS asset");
    const bundledCss =
      typeof cssAsset.source === "string"
        ? cssAsset.source
        : new TextDecoder().decode(cssAsset.source ?? new Uint8Array());

    assert.doesNotMatch(bundledCss, /@import\b/, "bundled CSS must not leave unresolved @import statements");
    assert.match(bundledCss, /--paper:/);
    assert.match(bundledCss, /--ink:/);
    assert.match(bundledCss, /--accent:/);
    assert.match(bundledCss, /--radius-lg:/);
    assert.match(bundledCss, /:root\[data-theme="dark"\]/);
    assert.match(bundledCss, /prefers-reduced-motion/);
    assert.match(bundledCss, /\.demo\s*\{[\s\S]*color:\s*var\(--ink\)/);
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
