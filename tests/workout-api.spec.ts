import { readFile } from "node:fs/promises";

import { decode } from "@bibixx/workoutkit/decode";
import { expect, test } from "@playwright/test";

import { HOME_WORKOUT_PRESET, SWIM_2300M_PRESET } from "../src/plugins/tools/workout/presets.ts";

const apiToken = process.env.WORKOUT_API_TOKEN || (process.env.SITE_BASE_URL ? "" : "playwright-local-workout-token");

function expectSecurityHeaders(headers: Record<string, string>): void {
  expect(headers["cache-control"]).toBe("no-store");
  expect(headers["x-content-type-options"]).toBe("nosniff");
  expect(headers["x-robots-tag"]).toBe("noindex, nofollow");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

test("unauthenticated POST /api/workout fails closed with 401 or 503 and security headers", async ({ request }) => {
  const response = await request.post("/api/workout", {
    headers: { "Content-Type": "application/json" },
    data: SWIM_2300M_PRESET.spec,
  });

  expect([401, 503]).toContain(response.status());
  expectSecurityHeaders(response.headers());
});

test("GET /api/workout returns 405 with Allow: POST", async ({ request }) => {
  const response = await request.get("/api/workout");
  expect(response.status()).toBe(405);
  expect(response.headers()["allow"]).toBe("POST");
  expectSecurityHeaders(response.headers());
});

test("unknown /api/* path returns 404 JSON with security headers", async ({ request }) => {
  const response = await request.post("/api/unknown-endpoint");
  expect(response.status()).toBe(404);
  expectSecurityHeaders(response.headers());
  const body: unknown = JSON.parse(await response.text());
  expect(isRecord(body)).toBe(true);
  if (isRecord(body)) {
    expect(body["ok"]).toBe(false);
    expect(body["error"]).toBe("not_found");
  }
});

test.describe("authenticated POST /api/workout", () => {
  test.skip(!apiToken, "WORKOUT_API_TOKEN is required for authenticated API tests against a remote deployment");

  test("2300m swim binary matches UI-downloaded .workout byte-for-byte with pinned referenceId", async ({
    page,
    request,
  }) => {
    const pinnedSwim = {
      ...SWIM_2300M_PRESET.spec,
      referenceId: "11111111-2222-4333-8444-555555555555",
    };

    const apiResponse = await request.post("/api/workout", {
      headers: {
        Authorization: `Bearer ${apiToken}`,
        "Content-Type": "application/json",
      },
      data: pinnedSwim,
    });

    expect(apiResponse.status()).toBe(200);
    expectSecurityHeaders(apiResponse.headers());
    expect(apiResponse.headers()["content-type"]).toBe("application/octet-stream");
    expect(apiResponse.headers()["content-disposition"]).toBe('attachment; filename="2300m-swim.workout"');

    const apiBytes = new Uint8Array(await apiResponse.body());
    expect(apiResponse.headers()["x-workout-bytes"]).toBe(String(apiBytes.byteLength));

    const decoded = decode(apiBytes);
    expect(decoded.referenceId).toBe(pinnedSwim.referenceId);
    expect(decoded.custom?.activity).toBe("swimming");
    expect(decoded.custom?.displayName).toBe("2300m swim");
    expect(decoded.custom?.blocks).toHaveLength(4);

    // Download via the browser-local UI with the exact same JSON and verify byte-for-byte equivalence.
    await page.goto("/tools/workout/");
    const editor = page.getByRole("textbox", { name: "workout json" });
    await editor.fill(JSON.stringify(pinnedSwim, null, 2));

    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("button", { name: /download \.workout/i }).click(),
    ]);
    expect(download.suggestedFilename()).toBe("2300m-swim.workout");
    const uiFilePath = await download.path();
    expect(uiFilePath).not.toBeNull();
    const uiBytes = new Uint8Array(await readFile(uiFilePath ?? ""));

    expect(Buffer.from(apiBytes).equals(Buffer.from(uiBytes))).toBe(true);
  });

  test("encodes home workout preset into a valid home-workout.workout binary", async ({ request }) => {
    const response = await request.post("/api/workout", {
      headers: {
        Authorization: `Bearer ${apiToken}`,
        "Content-Type": "application/json",
      },
      data: HOME_WORKOUT_PRESET.spec,
    });

    expect(response.status()).toBe(200);
    expectSecurityHeaders(response.headers());
    expect(response.headers()["content-type"]).toBe("application/octet-stream");
    expect(response.headers()["content-disposition"]).toBe('attachment; filename="home-workout.workout"');

    const bytes = new Uint8Array(await response.body());
    const decoded = decode(bytes);
    expect(decoded.custom?.activity).toBe("functionalStrengthTraining");
    expect(decoded.custom?.location).toBe("indoor");
    expect(decoded.custom?.displayName).toBe("home workout");
    expect(decoded.custom?.blocks).toHaveLength(2);
  });

  test("?format=preview returns deterministic identical JSON across repeated calls", async ({ request }) => {
    const headers = {
      Authorization: `Bearer ${apiToken}`,
      "Content-Type": "application/json",
    };

    const first = await request.post("/api/workout?format=preview", {
      headers,
      data: SWIM_2300M_PRESET.spec,
    });
    const second = await request.post("/api/workout?format=preview", {
      headers,
      data: SWIM_2300M_PRESET.spec,
    });

    expect(first.status()).toBe(200);
    expect(second.status()).toBe(200);
    expectSecurityHeaders(first.headers());

    const firstText = await first.text();
    const secondText = await second.text();
    expect(firstText).toBe(secondText);

    const parsed: unknown = JSON.parse(firstText);
    expect(isRecord(parsed)).toBe(true);
    if (isRecord(parsed)) {
      expect(parsed["ok"]).toBe(true);
      expect(parsed["filename"]).toBe("2300m-swim.workout");
      expect(typeof parsed["bytes"]).toBe("number");
      expect(Number(parsed["bytes"])).toBeGreaterThan(0);
      expect(isRecord(parsed["summary"])).toBe(true);
      if (isRecord(parsed["summary"])) {
        expect(parsed["summary"]["totalDistanceMeters"]).toBe(2300);
      }
      expect(Array.isArray(parsed["notices"])).toBe(true);
      if (Array.isArray(parsed["notices"])) {
        expect(parsed["notices"].length).toBeGreaterThan(0);
      }
    }
  });

  test("rejects incompatible workout payload with 400 and issues list", async ({ request }) => {
    const response = await request.post("/api/workout", {
      headers: {
        Authorization: `Bearer ${apiToken}`,
        "Content-Type": "application/json",
      },
      data: {
        name: "bad strength",
        activity: "functionalStrengthTraining",
        location: "indoor",
        blocks: [
          {
            iterations: 1,
            steps: [{ purpose: "work", goal: { type: "distance", value: 100, unit: "meters" } }],
          },
        ],
      },
    });

    expect(response.status()).toBe(400);
    expectSecurityHeaders(response.headers());
    const body: unknown = JSON.parse(await response.text());
    expect(isRecord(body)).toBe(true);
    if (isRecord(body)) {
      expect(body["ok"]).toBe(false);
      expect(body["error"]).toBe("invalid_workout");
      expect(Array.isArray(body["issues"])).toBe(true);
      if (Array.isArray(body["issues"])) {
        expect(body["issues"].some(issue => isRecord(issue) && String(issue["message"]).includes("distance"))).toBe(
          true,
        );
      }
    }
  });

  test("rejects non-JSON Content-Type with 415", async ({ request }) => {
    const response = await request.post("/api/workout", {
      headers: {
        Authorization: `Bearer ${apiToken}`,
        "Content-Type": "text/plain",
      },
      data: JSON.stringify(SWIM_2300M_PRESET.spec),
    });

    expect(response.status()).toBe(415);
    expectSecurityHeaders(response.headers());
  });
});
