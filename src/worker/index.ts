// Cloudflare Worker entrypoint for /api/* routes (static site assets bypass this worker via runWorkerFirst).

import { handleWorkoutApi, jsonResponse, type WorkoutApiEnv } from "./workout-api.ts";

export default {
  fetch(request: Request, env: WorkoutApiEnv): Response | Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/api/workout" || url.pathname === "/api/workout/") {
      return handleWorkoutApi(request, env);
    }

    return jsonResponse(
      {
        ok: false,
        error: "not_found",
        message: "unknown api endpoint",
      },
      404,
    );
  },
};
