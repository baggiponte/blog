import { expect, type Page, test } from "@playwright/test";

import { tools } from "../src/plugins/tools/catalog.ts";

// Errors a page throws or logs while loading, so a broken script fails the test instead of a blank tool.
function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (message.type() === "error") {
      errors.push(message.text());
    }
  });
  return errors;
}

test("the tools tab opens the index, which links every tool", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "tools", exact: true }).click();
  await expect(page).toHaveURL("/tools/");
  await expect(page.locator(".tool-list a")).toHaveCount(tools.length);
});

for (const tool of tools) {
  test(`${tool.slug} loads from the index without errors`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto("/tools/");
    await page.getByRole("link", { name: tool.name }).click();
    await expect(page).toHaveURL(`/tools/${tool.slug}/`);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(`${tool.name}.`);
    await expect(page.getByRole("link", { name: "tools", exact: true })).toHaveAttribute("aria-current", "page");
    expect(errors, tool.slug).toEqual([]);
  });
}

test("the formatter previews bold text as the unicode linkedin keeps", async ({ page }) => {
  await page.goto("/tools/formatter/");
  const editor = page.getByRole("textbox", { name: "post text" });
  await editor.click();
  await page.keyboard.press("ControlOrMeta+B");
  await page.keyboard.type("Hi 2");
  await expect(page.locator("#previewBody")).toHaveText("𝗛𝗶 𝟮");
});

test("preferiresti is in italian, the rest of the site in english", async ({ page }) => {
  await page.goto("/tools/preferiresti/");
  await expect(page.locator("html")).toHaveAttribute("lang", "it");
  await page.goto("/tools/");
  await expect(page.locator("html")).toHaveAttribute("lang", "en");
});
