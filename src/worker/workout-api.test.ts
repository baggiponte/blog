import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { decode } from "@bibixx/workoutkit/decode";

import { encodeWorkoutSpec } from "../plugins/tools/workout/codec.ts";
import { HOME_WORKOUT_PRESET, SWIM_2300M_PRESET } from "../plugins/tools/workout/presets.ts";
import worker from "./index.ts";
import { handleWorkoutApi, MAX_BODY_BYTES, type RateLimitBinding, type WorkoutApiEnv } from "./workout-api.ts";

const TEST_TOKEN = "test-workout-api-secret-token";

interface ErrorPayload {
  ok: false;
  error: string;
  message: string;
  issues?: { path: string; message: string }[];
}

interface PreviewPayload {
  ok: true;
  filename: string;
  bytes: number;
  summary: {
    totalDistanceMeters: number;
    formattedDistance: string | null;
    totalTimedSeconds: number;
    blockCount: number;
  };
  notices: string[];
  workout: {
    name: string;
    activity: string;
    location: string;
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseJsonUnknown(text: string): unknown {
  return JSON.parse(text);
}

async function readErrorPayload(response: Response): Promise<ErrorPayload> {
  const raw: unknown = parseJsonUnknown(await response.text());
  assert.ok(isRecord(raw), "expected JSON object error payload");
  assert.equal(raw["ok"], false);
  assert.equal(typeof raw["error"], "string");
  assert.equal(typeof raw["message"], "string");
  const error = String(raw["error"]);
  const message = String(raw["message"]);

  const rawIssues = raw["issues"];
  if (rawIssues === undefined) {
    return { ok: false, error, message };
  }
  assert.ok(Array.isArray(rawIssues), "expected issues array");
  const issues: { path: string; message: string }[] = [];
  for (const item of rawIssues) {
    assert.ok(isRecord(item));
    assert.equal(typeof item["path"], "string");
    assert.equal(typeof item["message"], "string");
    issues.push({ path: String(item["path"]), message: String(item["message"]) });
  }
  return { ok: false, error, message, issues };
}

function parsePreviewPayload(text: string): PreviewPayload {
  const raw: unknown = parseJsonUnknown(text);
  assert.ok(isRecord(raw), "expected JSON object preview payload");
  assert.equal(raw["ok"], true);
  assert.equal(typeof raw["filename"], "string");
  assert.equal(typeof raw["bytes"], "number");
  assert.ok(isRecord(raw["summary"]));
  assert.equal(typeof raw["summary"]["totalDistanceMeters"], "number");
  assert.ok(Array.isArray(raw["notices"]));
  assert.ok(isRecord(raw["workout"]));
  assert.equal(typeof raw["workout"]["name"], "string");
  assert.equal(typeof raw["workout"]["activity"], "string");
  assert.equal(typeof raw["workout"]["location"], "string");

  return {
    ok: true,
    filename: String(raw["filename"]),
    bytes: Number(raw["bytes"]),
    summary: {
      totalDistanceMeters: Number(raw["summary"]["totalDistanceMeters"]),
      formattedDistance:
        typeof raw["summary"]["formattedDistance"] === "string" ? raw["summary"]["formattedDistance"] : null,
      totalTimedSeconds: Number(raw["summary"]["totalTimedSeconds"]),
      blockCount: Number(raw["summary"]["blockCount"]),
    },
    notices: raw["notices"].map(String),
    workout: {
      name: String(raw["workout"]["name"]),
      activity: String(raw["workout"]["activity"]),
      location: String(raw["workout"]["location"]),
    },
  };
}

function assertSecurityHeaders(response: Response): void {
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.equal(response.headers.get("X-Content-Type-Options"), "nosniff");
  assert.equal(response.headers.get("X-Robots-Tag"), "noindex, nofollow");
}

function makePostRequest(
  body: string | ReadableStream<Uint8Array>,
  options?: {
    url?: string;
    token?: string | null;
    contentType?: string | null;
    accept?: string;
    contentLength?: string;
    ip?: string;
  },
): Request {
  const headers = new Headers();
  const token = options?.token === undefined ? TEST_TOKEN : options.token;
  if (token !== null) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const contentType = options?.contentType === undefined ? "application/json" : options.contentType;
  if (contentType !== null) {
    headers.set("Content-Type", contentType);
  }
  if (options?.accept !== undefined) {
    headers.set("Accept", options.accept);
  }
  if (options?.contentLength !== undefined) {
    headers.set("Content-Length", options.contentLength);
  }
  if (options?.ip !== undefined) {
    headers.set("CF-Connecting-IP", options.ip);
  }

  const init: RequestInit & { duplex?: "half" } = {
    method: "POST",
    headers,
    body,
  };
  if (body instanceof ReadableStream) {
    init.duplex = "half";
  }
  return new Request(options?.url ?? "https://baggiponte.com/api/workout", init);
}

describe("POST /api/workout worker handler", () => {
  test("fails closed with 503 when WORKOUT_API_TOKEN is missing or blank", async () => {
    for (const env of [{}, { WORKOUT_API_TOKEN: "   " }] satisfies WorkoutApiEnv[]) {
      const response = await handleWorkoutApi(makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec)), env);
      assert.equal(response.status, 503);
      assertSecurityHeaders(response);
      const body = await readErrorPayload(response);
      assert.equal(body.ok, false);
      assert.equal(body.error, "api_not_configured");
    }
  });

  test("rejects missing, malformed, or wrong bearer token with 401", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    const cases: Request[] = [
      makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), { token: null }),
      makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), { token: "wrong-token" }),
      new Request("https://baggiponte.com/api/workout", {
        method: "POST",
        headers: {
          Authorization: "Basic dXNlcjpwYXNz",
          "Content-Type": "application/json",
        },
        body: JSON.stringify(SWIM_2300M_PRESET.spec),
      }),
    ];

    for (const request of cases) {
      const response = await handleWorkoutApi(request, env);
      assert.equal(response.status, 401);
      assert.equal(response.headers.get("WWW-Authenticate"), 'Bearer realm="workout-api"');
      assertSecurityHeaders(response);
      const body = await readErrorPayload(response);
      assert.equal(body.ok, false);
      assert.equal(body.error, "unauthorized");
    }
  });

  test("enforces rate limiting before auth and returns 429 with Retry-After", async () => {
    const seenKeys: string[] = [];
    const rateLimiter: RateLimitBinding = {
      limit(options) {
        seenKeys.push(options.key);
        return Promise.resolve({ success: false });
      },
    };

    // Unauthenticated request still hits the rate limiter first to prevent brute-force token probing.
    const request = makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), {
      token: null,
      ip: "203.0.113.42",
    });
    const response = await handleWorkoutApi(request, {
      WORKOUT_API_TOKEN: TEST_TOKEN,
      WORKOUT_RATE_LIMIT: rateLimiter,
    });

    assert.equal(response.status, 429);
    assert.equal(response.headers.get("Retry-After"), "60");
    assertSecurityHeaders(response);
    assert.deepEqual(seenKeys, ["203.0.113.42"]);
    const body = await readErrorPayload(response);
    assert.equal(body.error, "rate_limited");
  });

  test("returns 405 with Allow: POST for non-POST methods", async () => {
    const request = new Request("https://baggiponte.com/api/workout", { method: "GET" });
    const response = await handleWorkoutApi(request, { WORKOUT_API_TOKEN: TEST_TOKEN });
    assert.equal(response.status, 405);
    assert.equal(response.headers.get("Allow"), "POST");
    assertSecurityHeaders(response);
    const body = await readErrorPayload(response);
    assert.equal(body.error, "method_not_allowed");
  });

  test("returns 415 when Content-Type is missing or not application/json", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };
    for (const contentType of [null, "text/plain", "application/octet-stream"]) {
      const response = await handleWorkoutApi(
        makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), { contentType }),
        env,
      );
      assert.equal(response.status, 415);
      assertSecurityHeaders(response);
      const body = await readErrorPayload(response);
      assert.equal(body.error, "unsupported_media_type");
    }
  });

  test("returns 413 for oversized Content-Length header and oversized chunked stream without Content-Length", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    const viaHeader = await handleWorkoutApi(makePostRequest("{}", { contentLength: String(MAX_BODY_BYTES + 1) }), env);
    assert.equal(viaHeader.status, 413);
    assertSecurityHeaders(viaHeader);
    assert.equal((await readErrorPayload(viaHeader)).error, "payload_too_large");

    // Stream chunks totaling > 32 KiB without setting Content-Length; reader must cancel once cap is crossed.
    let pulledChunks = 0;
    let cancelled = false;
    const chunk = new Uint8Array(8192).fill(0x20);
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulledChunks += 1;
        if (pulledChunks <= 10) {
          controller.enqueue(chunk);
        } else {
          controller.close();
        }
      },
      cancel() {
        cancelled = true;
      },
    });

    const viaStream = await handleWorkoutApi(makePostRequest(stream), env);
    assert.equal(viaStream.status, 413);
    assertSecurityHeaders(viaStream);
    assert.equal(cancelled, true);
    assert.ok(pulledChunks < 10, `expected stream to abort early, pulled ${pulledChunks} chunks`);
    assert.equal((await readErrorPayload(viaStream)).error, "payload_too_large");

    // Negative, NaN, or understated Content-Length headers still enforce the streamed 32 KiB body cap.
    for (const badLength of ["-1", "not-a-number", "10"]) {
      let count = 0;
      const oversizedStream = new ReadableStream<Uint8Array>({
        pull(controller) {
          count += 1;
          if (count <= 10) {
            controller.enqueue(chunk);
          } else {
            controller.close();
          }
        },
      });
      const response = await handleWorkoutApi(makePostRequest(oversizedStream, { contentLength: badLength }), env);
      assert.equal(response.status, 413, `expected 413 for Content-Length: ${badLength}`);
      assertSecurityHeaders(response);
      assert.equal((await readErrorPayload(response)).error, "payload_too_large");
    }
  });

  test("accepts case-insensitive Bearer scheme and sanitizes Content-Disposition filenames", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };
    const maliciousNameSpec = {
      ...SWIM_2300M_PRESET.spec,
      name: 'evil"\r\n; filename="pwned.exe',
    };

    const request = new Request("https://baggiponte.com/api/workout", {
      method: "POST",
      headers: {
        Authorization: `bearer ${TEST_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(maliciousNameSpec),
    });

    const response = await handleWorkoutApi(request, env);
    assert.equal(response.status, 200);
    assertSecurityHeaders(response);
    const disposition = response.headers.get("Content-Disposition") ?? "";
    assert.equal(disposition, 'attachment; filename="evil-filename-pwned-exe.workout"');
    assert.equal(/[\r\n]/.test(disposition), false);
  });

  test("returns 400 for malformed JSON, empty body, unknown ?format, and incompatible workouts", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    const malformed = await handleWorkoutApi(makePostRequest("{ broken"), env);
    assert.equal(malformed.status, 400);
    assertSecurityHeaders(malformed);
    const malformedBody = await readErrorPayload(malformed);
    assert.equal(malformedBody.error, "invalid_workout");
    assert.ok((malformedBody.issues?.length ?? 0) > 0);

    const empty = await handleWorkoutApi(makePostRequest("   "), env);
    assert.equal(empty.status, 400);
    assertSecurityHeaders(empty);

    const badFormat = await handleWorkoutApi(
      makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), {
        url: "https://baggiponte.com/api/workout?format=xml",
      }),
      env,
    );
    assert.equal(badFormat.status, 400);
    assertSecurityHeaders(badFormat);
    assert.equal((await readErrorPayload(badFormat)).error, "invalid_format");

    const invalidPayloads = [
      // energy goal rejected
      {
        name: "bad energy",
        activity: "running",
        blocks: [
          { iterations: 1, steps: [{ purpose: "work", goal: { type: "energy", value: 50, unit: "kilocalories" } }] },
        ],
      },
      // distance on strength rejected
      {
        name: "bad strength distance",
        activity: "functionalStrengthTraining",
        location: "indoor",
        blocks: [
          { iterations: 1, steps: [{ purpose: "work", goal: { type: "distance", value: 100, unit: "meters" } }] },
        ],
      },
      // reps field rejected
      {
        name: "bad reps",
        activity: "functionalStrengthTraining",
        blocks: [{ iterations: 1, steps: [{ purpose: "work", reps: 10, goal: { type: "open" } }] }],
      },
      // exceeds MAX_TOTAL_EXPANDED_STEPS (501)
      {
        name: "too many expanded steps",
        activity: "yoga",
        warmup: { goal: { type: "open" } },
        blocks: [
          {
            iterations: 50,
            steps: Array.from({ length: 10 }, () => ({ purpose: "work", goal: { type: "open" } })),
          },
        ],
      },
    ];

    for (const payload of invalidPayloads) {
      const response = await handleWorkoutApi(makePostRequest(JSON.stringify(payload)), env);
      assert.equal(response.status, 400);
      assertSecurityHeaders(response);
      const body = await readErrorPayload(response);
      assert.equal(body.error, "invalid_workout");
      assert.ok((body.issues?.length ?? 0) > 0);
    }
  });

  test("encodes valid 2300m swim and home workout presets to decodable .workout binaries", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    for (const [preset, expectedFilename] of [
      [SWIM_2300M_PRESET, "2300m-swim.workout"],
      [HOME_WORKOUT_PRESET, "home-workout.workout"],
    ] as const) {
      const response = await handleWorkoutApi(
        makePostRequest(JSON.stringify(preset.spec), {
          contentType: "application/json; charset=utf-8",
          accept: "*/*",
        }),
        env,
      );

      assert.equal(response.status, 200);
      assertSecurityHeaders(response);
      assert.equal(response.headers.get("Content-Type"), "application/octet-stream");
      assert.equal(response.headers.get("Content-Disposition"), `attachment; filename="${expectedFilename}"`);

      const bytes = new Uint8Array(await response.arrayBuffer());
      assert.equal(response.headers.get("Content-Length"), String(bytes.byteLength));
      assert.equal(response.headers.get("X-Workout-Bytes"), String(bytes.byteLength));

      const decoded = decode(bytes);
      assert.equal(decoded.custom?.displayName, preset.spec.name);
      assert.equal(decoded.custom?.activity, preset.spec.activity);
      assert.equal(decoded.custom?.location, preset.spec.location);
      assert.equal(decoded.custom?.blocks.length, preset.spec.blocks.length);
    }
  });

  test("returns deterministic identical JSON for ?format=preview and explicit Accept: application/json", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };
    const payload = JSON.stringify(SWIM_2300M_PRESET.spec);

    const first = await handleWorkoutApi(
      makePostRequest(payload, { url: "https://baggiponte.com/api/workout?format=preview" }),
      env,
    );
    const second = await handleWorkoutApi(
      makePostRequest(payload, { url: "https://baggiponte.com/api/workout?format=preview" }),
      env,
    );
    const viaAccept = await handleWorkoutApi(makePostRequest(payload, { accept: "application/json" }), env);

    assert.equal(first.status, 200);
    assert.equal(second.status, 200);
    assert.equal(viaAccept.status, 200);
    assertSecurityHeaders(first);
    assert.equal(first.headers.get("Content-Type"), "application/json; charset=utf-8");

    const firstText = await first.text();
    const secondText = await second.text();
    const acceptText = await viaAccept.text();
    assert.equal(firstText, secondText);
    assert.equal(firstText, acceptText);

    const parsed = parsePreviewPayload(firstText);
    assert.equal(parsed.ok, true);
    assert.equal(parsed.filename, "2300m-swim.workout");
    assert.ok(parsed.bytes > 0);
    assert.equal(parsed.summary.totalDistanceMeters, 2300);
    assert.equal(parsed.summary.formattedDistance, "2300 m");
    assert.ok(parsed.notices.length > 0);
    assert.equal(parsed.workout.name, "2300m swim");

    // Accept headers containing */* or application/octet-stream still return binary by default.
    const wildcardAccept = await handleWorkoutApi(
      makePostRequest(payload, { accept: "application/json, */*;q=0.8" }),
      env,
    );
    assert.equal(wildcardAccept.status, 200);
    assert.equal(wildcardAccept.headers.get("Content-Type"), "application/octet-stream");
  });

  test("UI encoder and API response produce identical bytes with pinned referenceId and identical plans without", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    const pinnedSpec = {
      ...SWIM_2300M_PRESET.spec,
      referenceId: "11111111-2222-4333-8444-555555555555",
    };
    const uiBytes = encodeWorkoutSpec(pinnedSpec);
    const apiResponse = await handleWorkoutApi(makePostRequest(JSON.stringify(pinnedSpec)), env);
    assert.equal(apiResponse.status, 200);
    const apiBytes = new Uint8Array(await apiResponse.arrayBuffer());
    assert.deepEqual(apiBytes, uiBytes);

    // Without referenceId, decoded CustomWorkout fields must match identically.
    const uiUnpinned = decode(encodeWorkoutSpec(HOME_WORKOUT_PRESET.spec));
    const apiUnpinnedResp = await handleWorkoutApi(makePostRequest(JSON.stringify(HOME_WORKOUT_PRESET.spec)), env);
    const apiUnpinned = decode(new Uint8Array(await apiUnpinnedResp.arrayBuffer()));

    assert.ok(uiUnpinned.custom !== undefined);
    assert.ok(apiUnpinned.custom !== undefined);
    assert.deepEqual(apiUnpinned.custom.toJSON(), uiUnpinned.custom.toJSON());
  });
});

describe("worker entrypoint router", () => {
  test("routes /api/workout and /api/workout/ to handleWorkoutApi and returns 404 JSON on unknown paths", async () => {
    const env: WorkoutApiEnv = { WORKOUT_API_TOKEN: TEST_TOKEN };

    for (const path of ["/api/workout", "/api/workout/"]) {
      const response = await worker.fetch(
        makePostRequest(JSON.stringify(SWIM_2300M_PRESET.spec), {
          url: `https://baggiponte.com${path}?format=preview`,
        }),
        env,
      );
      assert.equal(response.status, 200);
      assertSecurityHeaders(response);
      const body = parsePreviewPayload(await response.text());
      assert.equal(body.filename, "2300m-swim.workout");
    }

    const unknown = await worker.fetch(new Request("https://baggiponte.com/api/unknown", { method: "POST" }), env);
    assert.equal(unknown.status, 404);
    assertSecurityHeaders(unknown);
    const body = await readErrorPayload(unknown);
    assert.deepEqual(body, {
      ok: false,
      error: "not_found",
      message: "unknown api endpoint",
    });
  });
});
