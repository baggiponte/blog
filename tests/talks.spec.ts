import { expect, type Locator, test } from "@playwright/test";

import { listDecks } from "../src/talks/decks.ts";
import { slideCount } from "../src/talks/slides.ts";
import { forEachConcurrent } from "./concurrent.ts";

const HTTP_CONCURRENCY = 8;

// Where the element is on screen; it must be visible.
async function boxOf(locator: Locator): Promise<{ x: number; y: number; width: number; height: number }> {
  const box = await locator.boundingBox();
  if (box === null) {
    throw new Error(`${locator.toString()} is not visible`);
  }
  return box;
}

// Playwright runs from the repository root.
const root = process.cwd();
const decks = await Promise.all(
  (await listDecks(root)).map(async slug => ({ slug, count: await slideCount(root, slug) })),
);

test("catalog links every deck and unknown paths are real 404s", async ({ page, request }) => {
  expect((await page.goto("/talks/#talks"))?.status()).toBe(200);
  for (const { slug } of decks) {
    await expect(page.locator(`.talks a[href="/talks/${slug}/"]`).first()).toBeVisible();
  }
  const logos = await page
    .locator("img.logo")
    .evaluateAll(images => images.map(image => image.getAttribute("src") ?? ""));
  expect(logos.length).toBeGreaterThan(0);
  await forEachConcurrent(new Set(logos), HTTP_CONCURRENCY, async src => {
    expect((await request.get(src)).status(), src).toBe(200);
  });
  expect((await request.get("/talks/not-a-talk")).status()).toBe(404);
});

test("timeline lights up every appearance of the talk under the pointer", async ({ page }) => {
  await page.goto("/talks/#timeline");
  const dot = page.locator(".axis button").first();
  const talk = await dot.getAttribute("data-talk");
  const count = await page.locator(`.axis button[data-talk="${talk}"]`).count();
  await dot.hover();
  await expect(page.locator(".axis .on")).toHaveCount(count);
  await expect(page.locator(".timeline li.on")).toHaveCount(count);
  await expect(page.locator(".talks > article").first()).toBeHidden();
});

test("map shows a city's talks and lights up every city a talk went to", async ({ page }) => {
  // The map is the default view.
  await page.goto("/talks/");
  const milan = page.locator('.place[data-city="Milan"]');
  await milan.hover();
  const card = page.locator('.card[data-city="Milan"]');
  await expect(card).toBeVisible();
  await expect(page.locator(".map li.on")).toHaveCount(await page.locator('.map li[data-city="Milan"]').count());
  // The card stays open while the pointer crosses the bare map between the circle and the card.
  const circle = await boxOf(milan);
  const edge = await boxOf(card);
  await page.mouse.move(edge.x + 8, circle.y + circle.height / 2, { steps: 20 });
  await expect(card).toBeVisible();
  const row = page.locator(".map li[data-talk]").first();
  const talk = await row.getAttribute("data-talk");
  await row.click();
  const editions = page.locator(`.map li[data-talk="${talk}"]`);
  await expect(page.locator(".map li.on")).toHaveCount(await editions.count());
  // Every city the talk went to lights up, and no other.
  const cities = new Set(await editions.evaluateAll(rows => rows.map(item => item.getAttribute("data-city"))));
  await expect(page.locator(".place.on")).toHaveCount(cities.size);
  await expect(page.locator(".timeline")).toBeHidden();
});

test("the map tab does not jump to the top of the page", async ({ page }) => {
  await page.goto("/talks/");
  await page.mouse.wheel(0, 400);
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(0);
  const before = await page.evaluate(() => scrollY);
  // Click in place: a locator click would first scroll the tab into view.
  await page.locator('.views a[data-view="map"]').evaluate((tab: HTMLElement) => tab.click());
  await expect(page).toHaveURL(/#map$/);
  expect(await page.evaluate(() => scrollY)).toBe(before);
});

for (const { slug, count } of decks) {
  test(`${slug}: cover, direct slides, final slide and 404s`, async ({ page, request }) => {
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("response", response => {
      if (new URL(response.url()).origin === new URL(page.url()).origin && response.status() >= 400) {
        errors.push(`${response.status()} ${response.url()}`);
      }
    });
    const slideChecks = forEachConcurrent(
      Array.from({ length: count }, (_, i) => i + 1),
      HTTP_CONCURRENCY,
      async slide => {
        expect((await request.get(`/talks/${slug}/${slide}`, { maxRedirects: 0 })).status(), `slide ${slide}`).toBe(
          200,
        );
      },
    );
    const missingChecks = Promise.all(
      [`${count + 1}`, "assets/missing.js", "not-a-slide"].map(async suffix => {
        expect((await request.get(`/talks/${slug}/${suffix}`)).status(), suffix).toBe(404);
      }),
    );
    expect((await page.goto(`/talks/${slug}/`))?.status()).toBe(200);
    await expect(page.locator(".slidev-page-1")).toBeVisible();
    expect((await page.goto(`/talks/${slug}/${count}?clicks=1`))?.status()).toBe(200);
    await expect(page.locator(`.slidev-page-${count}`)).toBeVisible();
    await Promise.all([slideChecks, missingChecks]);
    expect(errors).toEqual([]);
  });
}

test("the map shows before the page's script runs, so nothing below it jumps", async ({ browser }) => {
  const context = await browser.newContext({ javaScriptEnabled: false });
  const page = await context.newPage();
  await page.goto("/talks/");
  await expect(page.locator(".talks > .map")).toBeVisible();
  await context.close();
});

test("map talk rows can be highlighted and cleared from the keyboard", async ({ page }) => {
  await page.goto("/talks/");
  const row = page.locator(".map li[data-talk]").first();
  const talk = await row.getAttribute("data-talk");
  const expectedCount = await page.locator(`.map li[data-talk="${talk}"]`).count();

  await row.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".map li.on")).toHaveCount(expectedCount);
  await page.keyboard.press("Escape");
  await expect(page.locator(".map li.on")).toHaveCount(0);
});
