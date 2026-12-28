import { readFile } from "node:fs/promises";

import { decode } from "@bibixx/workoutkit/decode";
import { expect, test } from "@playwright/test";

test("loads /tools/workout/ with zero external or /api/* requests, zero browser storage, and downloads valid 2300m swim binary", async ({
  page,
}) => {
  const externalRequests: string[] = [];
  const apiRequests: string[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    const baseOrigin = new URL(page.url() === "about:blank" ? request.url() : page.url()).origin;
    if ((url.protocol === "http:" || url.protocol === "https:") && url.origin !== baseOrigin) {
      externalRequests.push(request.url());
    }
    if (url.pathname.startsWith("/api/")) {
      apiRequests.push(request.url());
    }
  });

  await page.goto("/tools/workout/");
  const pageOrigin = new URL(page.url()).origin;

  await expect(page.getByRole("heading", { level: 1 })).toHaveText("workout.");
  await expect(page.locator("#previewName")).toHaveText("2300m swim");
  await expect(page.locator("#statsStrip")).toContainText("2300 m");
  await expect(page.locator("#stepList")).toContainText("Warmup");
  await expect(page.locator("#stepList")).toContainText("200m SL");
  await expect(page.locator("#stepList")).toContainText("100m IM");
  await expect(page.locator("#stepList")).toContainText("Cooldown");

  const downloadButton = page.getByRole("button", { name: /download \.workout/i });
  await expect(downloadButton).toBeEnabled();

  const [download] = await Promise.all([page.waitForEvent("download"), downloadButton.click()]);
  expect(download.suggestedFilename()).toBe("2300m-swim.workout");

  const filePath = await download.path();
  expect(filePath).not.toBeNull();
  const bytes = new Uint8Array(await readFile(filePath ?? ""));
  const decoded = decode(bytes);
  expect(decoded.custom?.activity).toBe("swimming");
  expect(decoded.custom?.location).toBe("outdoor");
  expect(decoded.custom?.displayName).toBe("2300m swim");
  expect(decoded.custom?.blocks).toHaveLength(4);
  expect(decoded.custom?.blocks[1]?.iterations).toBe(3);
  expect(decoded.custom?.blocks[1]?.steps[0]?.step.displayName).toBe("200m SL");
  expect(decoded.custom?.blocks[1]?.steps[2]?.step.displayName).toBe("100m IM");

  const storageState = await page.evaluate(() => ({
    localStorageLength: window.localStorage.length,
    sessionStorageLength: window.sessionStorage.length,
    cookie: document.cookie,
  }));
  expect(storageState).toEqual({
    localStorageLength: 0,
    sessionStorageLength: 0,
    cookie: "",
  });

  expect(externalRequests.filter(url => new URL(url).origin !== pageOrigin)).toEqual([]);
  expect(apiRequests).toEqual([]);
});

test("switches to home workout preset and downloads valid home-workout.workout binary", async ({ page }) => {
  await page.goto("/tools/workout/");
  await page.getByRole("button", { name: "home workout" }).click();

  await expect(page.locator("#previewName")).toHaveText("home workout");
  await expect(page.locator("#previewMeta")).toContainText("functional strength · indoor");
  await expect(page.locator("#stepList")).toContainText("Mobility warmup");
  await expect(page.locator("#stepList")).toContainText("Goblet squats · 12 reps");
  await expect(page.locator("#stepList")).toContainText("Stretching");

  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /download \.workout/i }).click(),
  ]);
  expect(download.suggestedFilename()).toBe("home-workout.workout");

  const filePath = await download.path();
  expect(filePath).not.toBeNull();
  const bytes = new Uint8Array(await readFile(filePath ?? ""));
  const decoded = decode(bytes);
  expect(decoded.custom?.activity).toBe("functionalStrengthTraining");
  expect(decoded.custom?.location).toBe("indoor");
  expect(decoded.custom?.displayName).toBe("home workout");
  expect(decoded.custom?.blocks).toHaveLength(2);
  expect(decoded.custom?.blocks[1]?.steps[0]?.step.goal.toJSON()).toEqual({ type: "open" });
});

test("activity and location selectors update compatibility info and JSON cleanly", async ({ page }) => {
  await page.goto("/tools/workout/");

  const activitySelect = page.getByLabel("workout activity");
  const locationSelect = page.getByLabel("workout location");
  const compatSummary = page.locator("#compatSummary");

  await activitySelect.selectOption("running");
  await expect(locationSelect).toBeEnabled();
  await expect(locationSelect).toHaveValue("outdoor");
  await expect(compatSummary).toContainText("speed / pace");
  await expect(compatSummary).toContainText("power");

  await locationSelect.selectOption("indoor");
  await expect(compatSummary).toContainText("speed / pace");
  await expect(compatSummary).not.toContainText("power");

  await activitySelect.selectOption("functionalStrengthTraining");
  await expect(locationSelect).toHaveValue("indoor");
  await expect(locationSelect).toBeDisabled();
  await expect(compatSummary).toContainText("goals: time, open");
  // The 2300m swim distance goals are now incompatible with functionalStrengthTraining.
  await expect(page.locator("#errorList")).toBeVisible();
  await expect(page.locator("#errorList")).toContainText('Goal "distance" is not supported');
  await expect(page.getByRole("button", { name: /download \.workout/i })).toBeDisabled();
});

test("malformed JSON and incompatible goals show clear errors and disable download", async ({ page }) => {
  await page.goto("/tools/workout/");

  const editor = page.getByRole("textbox", { name: "workout json" });
  const errorList = page.locator("#errorList");
  const downloadButton = page.getByRole("button", { name: /download \.workout/i });

  await editor.fill("{ broken json");
  await expect(editor).toHaveAttribute("aria-invalid", "true");
  await expect(errorList).toBeVisible();
  await expect(errorList).toContainText("JSON syntax error");
  await expect(downloadButton).toBeDisabled();

  await editor.fill(
    JSON.stringify({
      name: "bad strength",
      activity: "functionalStrengthTraining",
      location: "indoor",
      blocks: [
        {
          iterations: 3,
          steps: [
            { purpose: "work", label: "Squats", reps: 10, goal: { type: "distance", value: 50, unit: "meters" } },
          ],
        },
      ],
    }),
  );
  await expect(editor).toHaveAttribute("aria-invalid", "true");
  await expect(errorList).toBeVisible();
  await expect(errorList).toContainText("reps");
  await expect(errorList).toContainText('Goal "distance" is not supported');
  await expect(downloadButton).toBeDisabled();

  // Clicking format on compact valid JSON pretty-prints it and shows status confirmation.
  await editor.fill(
    JSON.stringify({
      name: "quick stretch",
      activity: "yoga",
      blocks: [{ iterations: 1, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    }),
  );
  await page.getByRole("button", { name: "format" }).click();
  await expect(editor).not.toHaveAttribute("aria-invalid", "true");
  await expect(page.locator("#status")).toHaveText("formatted json");
  await expect(downloadButton).toBeEnabled();
});

test("has zero horizontal overflow at iPhone 390×844 viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/tools/workout/");

  await expect(page.locator("#previewName")).toHaveText("2300m swim");
  const overflowClosed = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  expect(overflowClosed).toBe(true);

  await page.getByText("json spec for cli & agents").click();
  await page.getByText("http api for cli & agents").click();
  await page.getByText("format note & credits").click();
  const overflowOpen = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  expect(overflowOpen).toBe(true);
});

function parseRgb(css: string): [number, number, number] {
  const match = /rgb\((\d+),\s*(\d+),\s*(\d+)\)/.exec(css);
  expect(match).not.toBeNull();
  return [Number(match?.[1]), Number(match?.[2]), Number(match?.[3])];
}

function relativeLuminance([r, g, b]: [number, number, number]): number {
  const [lr, lg, lb] = [r, g, b].map(channel => {
    const s = channel / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * (lr ?? 0) + 0.7152 * (lg ?? 0) + 0.0722 * (lb ?? 0);
}

test("copySpecBtn immediately uses dark --muted contrast after toggling dark mode while details is closed", async ({
  page,
}) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/tools/workout/");

  // Toggle dark mode while the JSON spec <details> section is still closed.
  await page.getByRole("button", { name: "toggle dark mode" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");

  // Open <details> and immediately inspect #copySpecBtn computed colours (before any 140ms transition could settle).
  await page.getByText("json spec for cli & agents").click();
  const sample = await page.evaluate(() => {
    const button = document.querySelector("#copySpecBtn");
    const details = button?.closest("details");
    if (!(button instanceof HTMLElement) || !(details instanceof HTMLElement)) {
      return null;
    }
    const fg = getComputedStyle(button).color;
    const bg = getComputedStyle(details).backgroundColor;
    const expectedMuted = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim();
    return { fg, bg, expectedMuted };
  });

  expect(sample).not.toBeNull();
  // Dark --muted (#a8a18f) must apply immediately, never stale light #6c6656 (rgb(108, 102, 86)).
  expect(sample?.fg).toBe("rgb(168, 161, 143)");
  expect(sample?.expectedMuted).toBe("#a8a18f");

  const fgLum = relativeLuminance(parseRgb(sample?.fg ?? ""));
  const bgLum = relativeLuminance(parseRgb(sample?.bg ?? ""));
  const ratio = (Math.max(fgLum, bgLum) + 0.05) / (Math.min(fgLum, bgLum) + 0.05);
  expect(ratio).toBeGreaterThanOrEqual(4.5);
});
