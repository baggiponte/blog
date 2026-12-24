// Stateless Cloudflare Worker handler for POST /api/workout.
// Zero persistence, zero analytics, zero body/header/token logging, zero outbound calls.

import { encodeWorkoutSpec, previewWorkoutByteLength, workoutFilename } from "../plugins/tools/workout/codec.ts";
import { summarizeWorkout } from "../plugins/tools/workout/preview.ts";
import { parseWorkoutJson } from "../plugins/tools/workout/schema.ts";

export const MAX_BODY_BYTES = 32 * 1024;

export interface RateLimitOutcome {
  success: boolean;
}

export interface RateLimitBinding {
  limit(options: { key: string }): Promise<RateLimitOutcome>;
}

export interface WorkoutApiEnv {
  WORKOUT_API_TOKEN?: string;
  WORKOUT_RATE_LIMIT?: RateLimitBinding;
}

interface ReadBodySuccess {
  ok: true;
  text: string;
}

interface ReadBodyFailure {
  ok: false;
  kind: "too_large" | "invalid_utf8";
}

type ReadBodyResult = ReadBodySuccess | ReadBodyFailure;
type ResponseMode = "binary" | "preview";

const SECURITY_HEADERS: Readonly<Record<string, string>> = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
  "X-Robots-Tag": "noindex, nofollow",
};

export function jsonResponse(body: unknown, status: number, extraHeaders?: Readonly<Record<string, string>>): Response {
  const headers = new Headers(SECURITY_HEADERS);
  headers.set("Content-Type", "application/json; charset=utf-8");
  if (extraHeaders !== undefined) {
    for (const [key, value] of Object.entries(extraHeaders)) {
      headers.set(key, value);
    }
  }
  return new Response(JSON.stringify(body), { status, headers });
}

function extractBearerToken(headerValue: string | null): string | null {
  if (headerValue === null) {
    return null;
  }
  const match = /^Bearer\s+(\S+)$/i.exec(headerValue.trim());
  return match?.[1] ?? null;
}

async function constantTimeEqual(left: string, right: string): Promise<boolean> {
  const encoder = new TextEncoder();
  const [leftDigest, rightDigest] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(left)),
    crypto.subtle.digest("SHA-256", encoder.encode(right)),
  ]);
  const leftBytes = new Uint8Array(leftDigest);
  const rightBytes = new Uint8Array(rightDigest);
  if (leftBytes.length !== rightBytes.length) {
    return false;
  }
  let diff = 0;
  for (let index = 0; index < leftBytes.length; index += 1) {
    diff |= (leftBytes[index] ?? 0) ^ (rightBytes[index] ?? 0);
  }
  return diff === 0;
}

function isJsonContentType(headerValue: string | null): boolean {
  if (headerValue === null) {
    return false;
  }
  const mediaType = headerValue.split(";", 1)[0]?.trim().toLowerCase();
  return mediaType === "application/json";
}

function prefersJsonAccept(acceptHeader: string | null): boolean {
  if (acceptHeader === null) {
    return false;
  }
  const normalized = acceptHeader.toLowerCase();
  return (
    normalized.includes("application/json") &&
    !normalized.includes("*/*") &&
    !normalized.includes("application/octet-stream")
  );
}

function resolveResponseMode(request: Request): { ok: true; mode: ResponseMode } | { ok: false } {
  const url = new URL(request.url);
  const formatParam = url.searchParams.get("format");
  if (formatParam !== null) {
    if (formatParam === "preview" || formatParam === "binary") {
      return { ok: true, mode: formatParam };
    }
    return { ok: false };
  }
  return {
    ok: true,
    mode: prefersJsonAccept(request.headers.get("Accept")) ? "preview" : "binary",
  };
}

async function readBoundedBodyText(request: Request, maxBytes: number): Promise<ReadBodyResult> {
  if (request.body === null) {
    return { ok: true, text: "" };
  }

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel();
        return { ok: false, kind: "too_large" };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  try {
    const decoder = new TextDecoder("utf-8", { fatal: true });
    return { ok: true, text: decoder.decode(combined) };
  } catch {
    return { ok: false, kind: "invalid_utf8" };
  }
}

export async function handleWorkoutApi(request: Request, env: WorkoutApiEnv): Promise<Response> {
  if (request.method !== "POST") {
    return jsonResponse(
      {
        ok: false,
        error: "method_not_allowed",
        message: "use POST /api/workout with application/json",
      },
      405,
      { Allow: "POST" },
    );
  }

  if (env.WORKOUT_RATE_LIMIT !== undefined) {
    const rawIp = request.headers.get("CF-Connecting-IP")?.trim();
    const key = rawIp !== undefined && rawIp.length > 0 ? rawIp : "anonymous";
    const { success } = await env.WORKOUT_RATE_LIMIT.limit({ key });
    if (!success) {
      return jsonResponse(
        {
          ok: false,
          error: "rate_limited",
          message: "rate limit exceeded; try again shortly",
        },
        429,
        { "Retry-After": "60" },
      );
    }
  }

  const expectedToken = env.WORKOUT_API_TOKEN?.trim();
  if (expectedToken === undefined || expectedToken.length === 0) {
    return jsonResponse(
      {
        ok: false,
        error: "api_not_configured",
        message: "workout api token is not configured",
      },
      503,
    );
  }

  const providedToken = extractBearerToken(request.headers.get("Authorization"));
  if (providedToken === null || !(await constantTimeEqual(providedToken, expectedToken))) {
    return jsonResponse(
      {
        ok: false,
        error: "unauthorized",
        message: "missing or invalid bearer token",
      },
      401,
      { "WWW-Authenticate": 'Bearer realm="workout-api"' },
    );
  }

  if (!isJsonContentType(request.headers.get("Content-Type"))) {
    return jsonResponse(
      {
        ok: false,
        error: "unsupported_media_type",
        message: "Content-Type must be application/json",
      },
      415,
    );
  }

  const rawContentLength = request.headers.get("Content-Length");
  if (rawContentLength !== null) {
    const parsedLength = Number.parseInt(rawContentLength, 10);
    if (Number.isFinite(parsedLength) && parsedLength > MAX_BODY_BYTES) {
      return jsonResponse(
        {
          ok: false,
          error: "payload_too_large",
          message: `request body exceeds ${MAX_BODY_BYTES} bytes`,
        },
        413,
      );
    }
  }

  const bodyResult = await readBoundedBodyText(request, MAX_BODY_BYTES);
  if (!bodyResult.ok) {
    if (bodyResult.kind === "too_large") {
      return jsonResponse(
        {
          ok: false,
          error: "payload_too_large",
          message: `request body exceeds ${MAX_BODY_BYTES} bytes`,
        },
        413,
      );
    }
    return jsonResponse(
      {
        ok: false,
        error: "invalid_encoding",
        message: "request body must be valid UTF-8 JSON",
      },
      400,
    );
  }

  const modeResult = resolveResponseMode(request);
  if (!modeResult.ok) {
    return jsonResponse(
      {
        ok: false,
        error: "invalid_format",
        message: "format must be 'binary' or 'preview'",
      },
      400,
    );
  }

  if (bodyResult.text.trim().length === 0) {
    return jsonResponse(
      {
        ok: false,
        error: "invalid_workout",
        message: "request body is empty",
        issues: [{ path: "$", message: "Request body must contain a workout JSON object." }],
      },
      400,
    );
  }

  const parsed = parseWorkoutJson(bodyResult.text);
  if (!parsed.ok) {
    return jsonResponse(
      {
        ok: false,
        error: "invalid_workout",
        message: "workout validation failed",
        issues: parsed.issues,
      },
      400,
    );
  }

  const spec = parsed.spec;
  const filename = workoutFilename(spec.name);

  if (modeResult.mode === "preview") {
    const summary = summarizeWorkout(spec);
    const bytes = previewWorkoutByteLength(spec);
    return jsonResponse(
      {
        ok: true,
        filename,
        bytes,
        summary,
        notices: summary.notices,
        workout: spec,
      },
      200,
    );
  }

  const bytes = encodeWorkoutSpec(spec);
  const headers = new Headers(SECURITY_HEADERS);
  headers.set("Content-Type", "application/octet-stream");
  headers.set("Content-Disposition", `attachment; filename="${filename}"`);
  headers.set("Content-Length", String(bytes.byteLength));
  headers.set("X-Workout-Bytes", String(bytes.byteLength));

  return new Response(new Uint8Array(bytes), { status: 200, headers });
}
