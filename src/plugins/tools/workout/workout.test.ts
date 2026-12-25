import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  createWorkoutDownload,
  decodeWorkoutBytes,
  encodeWorkoutSpec,
  previewWorkoutByteLength,
  workoutFilename,
} from "./codec.ts";
import { ACTIVITY_COMPATIBILITY, SUPPORTED_ACTIVITIES, isAlertAllowed, isGoalAllowed } from "./compatibility.ts";
import { HOME_WORKOUT_PRESET, SWIM_2300M_PRESET } from "./presets.ts";
import { formatAlert, formatDuration, formatGoal, summarizeWorkout } from "./preview.ts";
import {
  MAX_BLOCKS,
  MAX_LABEL_LENGTH,
  MAX_NAME_LENGTH,
  MAX_STEPS_PER_BLOCK,
  MAX_TOTAL_EXPANDED_STEPS,
  parseWorkoutJson,
  validateWorkoutSpec,
} from "./schema.ts";

describe("compatibility matrix", () => {
  test("defines all 14 native Apple Workout app CustomWorkout activities", () => {
    assert.equal(SUPPORTED_ACTIVITIES.length, 14);
    for (const activity of SUPPORTED_ACTIVITIES) {
      const entry = ACTIVITY_COMPATIBILITY[activity];
      assert.equal(entry.activity, activity);
      assert.ok(entry.locations.includes(entry.defaultLocation));
      for (const loc of entry.locations) {
        const caps = entry.capabilities[loc];
        assert.ok(caps !== undefined, `${activity} missing capabilities for ${loc}`);
        assert.ok(caps.goals.includes("time"));
        assert.ok(caps.goals.includes("open"));
        assert.ok(caps.alerts.includes("heartRateZone"));
        assert.ok(caps.alerts.includes("heartRateRange"));
      }
    }
  });

  test("enforces per-location goal and alert rules", () => {
    assert.equal(isGoalAllowed("swimming", "outdoor", "poolSwimDistanceWithTime"), true);
    assert.equal(isGoalAllowed("running", "outdoor", "poolSwimDistanceWithTime"), false);
    assert.equal(isGoalAllowed("cycling", "outdoor", "distance"), true);
    assert.equal(isGoalAllowed("cycling", "indoor", "distance"), false);
    assert.equal(isGoalAllowed("rowing", "outdoor", "distance"), true);
    assert.equal(isGoalAllowed("rowing", "indoor", "distance"), false);
    assert.equal(isGoalAllowed("functionalStrengthTraining", "indoor", "distance"), false);

    assert.equal(isAlertAllowed("running", "outdoor", "powerRange"), true);
    assert.equal(isAlertAllowed("running", "indoor", "powerRange"), false);
    assert.equal(isAlertAllowed("running", "indoor", "speedRange"), true);
    assert.equal(isAlertAllowed("cycling", "indoor", "speedRange"), false);
    assert.equal(isAlertAllowed("cycling", "indoor", "powerZone"), true);
    assert.equal(isAlertAllowed("swimming", "outdoor", "cadenceThreshold"), false);
  });
});

describe("presets and binary encode/decode roundtrip", () => {
  test("2300m swim preset validates, totals exactly 2300 m, and roundtrips cleanly", () => {
    const validated = validateWorkoutSpec(SWIM_2300M_PRESET.spec);
    assert.equal(validated.ok, true);
    if (!validated.ok) {
      return;
    }

    const summary = summarizeWorkout(validated.spec);
    assert.equal(summary.totalDistanceMeters, 2300);
    assert.equal(summary.formattedDistance, "2300 m");
    assert.equal(summary.blockCount, 4);
    assert.equal(summary.usesStepLabels, true);
    assert.ok(summary.notices.some(notice => notice.includes("iOS 18+")));
    assert.ok(summary.notices.some(notice => notice.toLowerCase().includes("pool length")));

    const refId = "11111111-2222-4333-8444-555555555555";
    const bytes = encodeWorkoutSpec(validated.spec, refId);
    assert.ok(bytes.byteLength > 0);

    const decoded = decodeWorkoutBytes(bytes);
    assert.equal(decoded.referenceId, refId);
    assert.ok(decoded.custom !== undefined);
    assert.equal(decoded.custom.activity, "swimming");
    assert.equal(decoded.custom.location, "outdoor");
    assert.equal(decoded.custom.displayName, "2300m swim");
    assert.equal(decoded.custom.warmup?.displayName, "Warmup");
    assert.deepEqual(decoded.custom.warmup?.goal.toJSON(), {
      type: "distance",
      distance: { value: 400, unit: "meters" },
    });
    assert.equal(decoded.custom.blocks.length, 4);

    // Block 2: 3 × (200m SL + 20s Rest + 100m IM + 30s Rest)
    const mainBlock = decoded.custom.blocks[1];
    assert.ok(mainBlock !== undefined);
    assert.equal(mainBlock.iterations, 3);
    assert.equal(mainBlock.steps.length, 4);
    assert.equal(mainBlock.steps[0]?.purpose, "work");
    assert.equal(mainBlock.steps[0]?.step.displayName, "200m SL");
    assert.deepEqual(mainBlock.steps[0]?.step.goal.toJSON(), {
      type: "distance",
      distance: { value: 200, unit: "meters" },
    });
    assert.equal(mainBlock.steps[2]?.purpose, "work");
    assert.equal(mainBlock.steps[2]?.step.displayName, "100m IM");
    assert.deepEqual(mainBlock.steps[2]?.step.goal.toJSON(), {
      type: "distance",
      distance: { value: 100, unit: "meters" },
    });

    assert.equal(decoded.custom.cooldown?.displayName, "Cooldown");
    assert.deepEqual(decoded.custom.cooldown?.goal.toJSON(), {
      type: "distance",
      distance: { value: 200, unit: "meters" },
    });
  });

  test("home workout preset validates and roundtrips functionalStrengthTraining with time + open goals", () => {
    const validated = validateWorkoutSpec(HOME_WORKOUT_PRESET.spec);
    assert.equal(validated.ok, true);
    if (!validated.ok) {
      return;
    }

    const summary = summarizeWorkout(validated.spec);
    assert.equal(summary.totalDistanceMeters, 0);
    assert.equal(summary.formattedDistance, null);
    // Warmup 180s + Block 1: 3 * (40+20+40+20+40+60 = 220s) = 660s + Block 2: 3 * (60+60 = 120s) = 360s -> 1200s (20m)
    assert.equal(summary.totalTimedSeconds, 1200);
    assert.equal(summary.formattedDuration, "20m");
    // Open steps: 3 * 2 in block 2 + 1 cooldown = 7
    assert.equal(summary.openStepCount, 7);
    assert.ok(summary.notices.some(notice => notice.toLowerCase().includes("reps")));

    const download = createWorkoutDownload(validated.spec);
    assert.equal(download.filename, "home-workout.workout");
    assert.equal(download.bytes.byteLength, download.blob.size);

    const decoded = decodeWorkoutBytes(download.bytes);
    assert.equal(decoded.custom?.activity, "functionalStrengthTraining");
    assert.equal(decoded.custom?.location, "indoor");
    assert.equal(decoded.custom?.displayName, "home workout");
    assert.equal(decoded.custom?.warmup?.displayName, "Mobility warmup");
    assert.equal(decoded.custom?.blocks.length, 2);
    assert.equal(decoded.custom?.blocks[0]?.iterations, 3);
    assert.equal(decoded.custom?.blocks[1]?.steps[0]?.step.displayName, "Goblet squats · 12 reps");
    assert.deepEqual(decoded.custom?.blocks[1]?.steps[0]?.step.goal.toJSON(), { type: "open" });
    assert.equal(decoded.custom?.cooldown?.displayName, "Stretching");
    assert.deepEqual(decoded.custom?.cooldown?.goal.toJSON(), { type: "open" });
  });

  test("traditionalStrengthTraining fixture defaults location to indoor and roundtrips", () => {
    const parsed = validateWorkoutSpec({
      name: "upper body strength",
      activity: "traditionalStrengthTraining",
      blocks: [
        {
          iterations: 4,
          steps: [
            { purpose: "work", label: "Bench press · 5 reps", goal: { type: "open" } },
            { purpose: "recovery", label: "Rest", goal: { type: "time", value: 2, unit: "minutes" } },
          ],
        },
      ],
    });
    assert.equal(parsed.ok, true);
    if (!parsed.ok) {
      return;
    }
    assert.equal(parsed.spec.location, "indoor");

    const decoded = decodeWorkoutBytes(encodeWorkoutSpec(parsed.spec));
    assert.equal(decoded.custom?.activity, "traditionalStrengthTraining");
    assert.equal(decoded.custom?.location, "indoor");
    assert.equal(decoded.custom?.blocks[0]?.iterations, 4);
    assert.equal(decoded.custom?.blocks[0]?.steps[0]?.step.displayName, "Bench press · 5 reps");
  });

  test("running outdoor with HR zone, speed range, cadence threshold, and power range alerts roundtrips", () => {
    const parsed = validateWorkoutSpec({
      name: "tempo run",
      activity: "running",
      location: "outdoor",
      warmup: {
        label: "Easy jog",
        goal: { type: "time", value: 10, unit: "minutes" },
        alert: { type: "heartRateZone", zone: 2 },
      },
      blocks: [
        {
          iterations: 3,
          steps: [
            {
              purpose: "work",
              label: "Threshold",
              goal: { type: "distance", value: 1, unit: "kilometers" },
              alert: { type: "speedRange", min: 13.5, max: 14.5, unit: "kilometersPerHour", metric: "average" },
            },
            {
              purpose: "work",
              label: "Quick feet",
              goal: { type: "time", value: 90, unit: "seconds" },
              alert: { type: "cadenceThreshold", value: 180 },
            },
            {
              purpose: "work",
              label: "Hill power",
              goal: { type: "time", value: 2, unit: "minutes" },
              alert: { type: "powerRange", min: 280, max: 320, unit: "watts", metric: "current" },
            },
            {
              purpose: "recovery",
              label: "Float",
              goal: { type: "time", value: 2, unit: "minutes" },
              alert: { type: "heartRateRange", min: 125, max: 140 },
            },
          ],
        },
      ],
      cooldown: {
        label: "Walk down",
        goal: { type: "open" },
      },
    });
    assert.equal(parsed.ok, true);
    if (!parsed.ok) {
      return;
    }

    const decoded = decodeWorkoutBytes(encodeWorkoutSpec(parsed.spec));
    assert.equal(decoded.custom?.activity, "running");
    assert.equal(decoded.custom?.location, "outdoor");
    assert.deepEqual(decoded.custom?.warmup?.alert?.toJSON(), { type: "heartRateZone", zone: 2 });

    const steps = decoded.custom?.blocks[0]?.steps;
    assert.ok(steps !== undefined);
    assert.deepEqual(steps[0]?.step.alert?.toJSON(), {
      type: "speedRange",
      min: { distance: { value: 13.5, unit: "kilometers" }, time: { value: 1, unit: "hours" } },
      max: { distance: { value: 14.5, unit: "kilometers" }, time: { value: 1, unit: "hours" } },
      metric: "average",
    });
    assert.deepEqual(steps[1]?.step.alert?.toJSON(), {
      type: "cadenceThreshold",
      threshold: { value: 180, unit: "countPerMinute" },
    });
    // @bibixx/workoutkit omits the default "current" metric from toJSON(), keeping only non-default "average".
    assert.deepEqual(steps[2]?.step.alert?.toJSON(), {
      type: "powerRange",
      min: { value: 280, unit: "watts" },
      max: { value: 320, unit: "watts" },
    });
    assert.deepEqual(steps[3]?.step.alert?.toJSON(), {
      type: "heartRateRange",
      min: { value: 125, unit: "beatsPerMinute" },
      max: { value: 140, unit: "beatsPerMinute" },
    });
  });

  test("swimming poolSwimDistanceWithTime send-off goal roundtrips", () => {
    const parsed = validateWorkoutSpec({
      name: "send-off 100s",
      activity: "swimming",
      blocks: [
        {
          iterations: 10,
          steps: [
            {
              purpose: "work",
              label: "100m on 1:50",
              goal: {
                type: "poolSwimDistanceWithTime",
                distance: 100,
                distanceUnit: "meters",
                time: 110,
                timeUnit: "seconds",
              },
            },
          ],
        },
      ],
    });
    assert.equal(parsed.ok, true);
    if (!parsed.ok) {
      return;
    }

    const summary = summarizeWorkout(parsed.spec);
    assert.equal(summary.totalDistanceMeters, 1000);
    assert.equal(summary.formattedDistance, "1000 m");
    assert.equal(summary.usesSendOffGoal, true);
    assert.ok(summary.notices.some(notice => notice.includes("send-off")));

    const decoded = decodeWorkoutBytes(encodeWorkoutSpec(parsed.spec));
    assert.deepEqual(decoded.custom?.blocks[0]?.steps[0]?.step.goal.toJSON(), {
      type: "poolSwimDistanceWithTime",
      poolSwimDistanceWithTime: {
        distance: { value: 100, unit: "meters" },
        time: { value: 110, unit: "seconds" },
      },
    });
  });
});

describe("validation error handling", () => {
  test("rejects malformed JSON", () => {
    const result = parseWorkoutJson("{ not valid json");
    assert.equal(result.ok, false);
    if (!result.ok) {
      assert.equal(result.issues[0]?.path, "$");
      assert.match(result.issues[0]?.message ?? "", /json syntax error/i);
    }
  });

  test("rejects energy goals with an explicit Apple WorkoutKit explanation", () => {
    const result = validateWorkoutSpec({
      name: "bad energy",
      activity: "running",
      blocks: [
        {
          iterations: 1,
          steps: [{ purpose: "work", goal: { type: "energy", value: 100, unit: "kilocalories" } }],
        },
      ],
    });
    assert.equal(result.ok, false);
    if (!result.ok) {
      assert.ok(
        result.issues.some(issue => issue.message.includes("energy") && issue.message.includes("CustomWorkout")),
      );
    }
  });

  test("rejects distance goal on strength and indoor cycling", () => {
    for (const fixture of [
      {
        name: "bad strength distance",
        activity: "functionalStrengthTraining",
        location: "indoor",
        blocks: [
          { iterations: 1, steps: [{ purpose: "work", goal: { type: "distance", value: 100, unit: "meters" } }] },
        ],
      },
      {
        name: "bad indoor cycling distance",
        activity: "cycling",
        location: "indoor",
        blocks: [
          { iterations: 1, steps: [{ purpose: "work", goal: { type: "distance", value: 5, unit: "kilometers" } }] },
        ],
      },
    ]) {
      const result = validateWorkoutSpec(fixture);
      assert.equal(result.ok, false);
      if (!result.ok) {
        assert.ok(result.issues.some(issue => issue.path.endsWith(".goal.type") && issue.message.includes("distance")));
      }
    }
  });

  test("rejects unsupported alerts for the selected activity and location", () => {
    const result = validateWorkoutSpec({
      name: "indoor run power",
      activity: "running",
      location: "indoor",
      blocks: [
        {
          iterations: 1,
          steps: [
            {
              purpose: "work",
              goal: { type: "time", value: 5, unit: "minutes" },
              alert: { type: "powerZone", zone: 3 },
            },
          ],
        },
      ],
    });
    assert.equal(result.ok, false);
    if (!result.ok) {
      assert.ok(result.issues.some(issue => issue.path.endsWith(".alert.type") && issue.message.includes("powerZone")));
    }
  });

  test("rejects unsupported activity and invalid location", () => {
    const badActivity = validateWorkoutSpec({
      name: "bad sport",
      activity: "pickleball",
      blocks: [{ iterations: 1, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    });
    assert.equal(badActivity.ok, false);
    if (!badActivity.ok) {
      assert.ok(badActivity.issues.some(issue => issue.path === "$.activity"));
    }

    const badLocation = validateWorkoutSpec({
      name: "indoor swim",
      activity: "swimming",
      location: "indoor",
      blocks: [{ iterations: 1, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    });
    assert.equal(badLocation.ok, false);
    if (!badLocation.ok) {
      assert.ok(badLocation.issues.some(issue => issue.path === "$.location" && issue.message.includes("outdoor")));
    }
  });

  test("rejects nested blocks and reps/weight keys with clear guidance", () => {
    const nested = validateWorkoutSpec({
      name: "nested",
      activity: "running",
      blocks: [
        {
          iterations: 2,
          steps: [
            {
              purpose: "work",
              goal: { type: "open" },
              blocks: [],
            },
          ],
        },
      ],
    });
    assert.equal(nested.ok, false);
    if (!nested.ok) {
      assert.ok(nested.issues.some(issue => issue.message.toLowerCase().includes("flat interval blocks")));
    }

    const strengthKeys = validateWorkoutSpec({
      name: "strength reps",
      activity: "functionalStrengthTraining",
      blocks: [
        {
          iterations: 3,
          steps: [
            {
              purpose: "work",
              label: "Squats",
              reps: 12,
              weight: "20kg",
              goal: { type: "open" },
            },
          ],
        },
      ],
    });
    assert.equal(strengthKeys.ok, false);
    if (!strengthKeys.ok) {
      assert.ok(strengthKeys.issues.some(issue => issue.path.endsWith(".reps") && issue.message.includes("label")));
      assert.ok(strengthKeys.issues.some(issue => issue.path.endsWith(".weight") && issue.message.includes("label")));
    }
  });

  test("rejects invalid iterations, inverted ranges, and empty workouts", () => {
    const badIterations = validateWorkoutSpec({
      name: "bad iter",
      activity: "yoga",
      blocks: [{ iterations: 0, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    });
    assert.equal(badIterations.ok, false);

    const floatIterations = validateWorkoutSpec({
      name: "float iter",
      activity: "yoga",
      blocks: [{ iterations: 2.5, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    });
    assert.equal(floatIterations.ok, false);

    const invertedRange = validateWorkoutSpec({
      name: "inverted hr",
      activity: "running",
      blocks: [
        {
          iterations: 1,
          steps: [
            {
              purpose: "work",
              goal: { type: "time", value: 5, unit: "minutes" },
              alert: { type: "heartRateRange", min: 170, max: 140 },
            },
          ],
        },
      ],
    });
    assert.equal(invertedRange.ok, false);
    if (!invertedRange.ok) {
      assert.ok(invertedRange.issues.some(issue => issue.message.includes("less than or equal")));
    }

    const emptyWorkout = validateWorkoutSpec({
      name: "empty",
      activity: "yoga",
      blocks: [],
    });
    assert.equal(emptyWorkout.ok, false);

    const warmupOnly = validateWorkoutSpec({
      name: "warmup only",
      activity: "yoga",
      warmup: { goal: { type: "time", value: 10, unit: "minutes" } },
      blocks: [],
    });
    assert.equal(warmupOnly.ok, true);
  });

  test("enforces shared complexity bounds for names, labels, blocks, steps, and expanded steps", () => {
    const longName = validateWorkoutSpec({
      name: "a".repeat(MAX_NAME_LENGTH + 1),
      activity: "yoga",
      blocks: [{ iterations: 1, steps: [{ purpose: "work", goal: { type: "open" } }] }],
    });
    assert.equal(longName.ok, false);
    if (!longName.ok) {
      assert.ok(longName.issues.some(issue => issue.path === "$.name" && issue.message.includes("200")));
    }

    const longLabel = validateWorkoutSpec({
      name: "ok name",
      activity: "yoga",
      blocks: [
        {
          iterations: 1,
          steps: [{ purpose: "work", label: "x".repeat(MAX_LABEL_LENGTH + 1), goal: { type: "open" } }],
        },
      ],
    });
    assert.equal(longLabel.ok, false);
    if (!longLabel.ok) {
      assert.ok(longLabel.issues.some(issue => issue.path === "$.blocks[0].steps[0].label"));
    }

    const tooManyBlocks = validateWorkoutSpec({
      name: "many blocks",
      activity: "yoga",
      blocks: Array.from({ length: MAX_BLOCKS + 1 }, () => ({
        iterations: 1,
        steps: [{ purpose: "work", goal: { type: "open" } }],
      })),
    });
    assert.equal(tooManyBlocks.ok, false);
    if (!tooManyBlocks.ok) {
      assert.ok(tooManyBlocks.issues.some(issue => issue.path === "$.blocks" && issue.message.includes("50")));
      assert.ok(!tooManyBlocks.issues.some(issue => issue.message.includes("at least one step")));
    }

    const tooManyStepsPerBlock = validateWorkoutSpec({
      name: "many steps",
      activity: "yoga",
      blocks: [
        {
          iterations: 1,
          steps: Array.from({ length: MAX_STEPS_PER_BLOCK + 1 }, () => ({
            purpose: "work",
            goal: { type: "open" },
          })),
        },
      ],
    });
    assert.equal(tooManyStepsPerBlock.ok, false);
    if (!tooManyStepsPerBlock.ok) {
      assert.ok(tooManyStepsPerBlock.issues.some(issue => issue.path === "$.blocks[0].steps"));
      assert.ok(!tooManyStepsPerBlock.issues.some(issue => issue.message.includes("at least one step")));
    }

    // 50 iterations * 10 steps = 500 expanded steps (exact limit allowed).
    const exactExpandedLimit = validateWorkoutSpec({
      name: "exact 500",
      activity: "yoga",
      blocks: [
        {
          iterations: 50,
          steps: Array.from({ length: 10 }, () => ({ purpose: "work", goal: { type: "open" } })),
        },
      ],
    });
    assert.equal(exactExpandedLimit.ok, true);

    // Adding a warmup pushes expanded steps to 501 (> MAX_TOTAL_EXPANDED_STEPS).
    const overExpandedLimit = validateWorkoutSpec({
      name: "over 500",
      activity: "yoga",
      warmup: { goal: { type: "open" } },
      blocks: [
        {
          iterations: 50,
          steps: Array.from({ length: 10 }, () => ({ purpose: "work", goal: { type: "open" } })),
        },
      ],
    });
    assert.equal(overExpandedLimit.ok, false);
    if (!overExpandedLimit.ok) {
      assert.ok(
        overExpandedLimit.issues.some(
          issue => issue.path === "$.blocks" && issue.message.includes(String(MAX_TOTAL_EXPANDED_STEPS)),
        ),
      );
    }
  });
});

describe("deterministic preview byte size and referenceId generation", () => {
  test("previewWorkoutByteLength is deterministic and matches pinned referenceId binary length", () => {
    const first = previewWorkoutByteLength(SWIM_2300M_PRESET.spec);
    const second = previewWorkoutByteLength(SWIM_2300M_PRESET.spec);
    assert.equal(first, second);
    assert.ok(first > 0);

    const pinned = {
      ...SWIM_2300M_PRESET.spec,
      referenceId: "11111111-2222-4333-8444-555555555555",
    };
    assert.equal(previewWorkoutByteLength(pinned), encodeWorkoutSpec(pinned).byteLength);
  });

  test("omitting referenceId generates a fresh uppercase UUIDv4 per binary export", () => {
    const first = decodeWorkoutBytes(encodeWorkoutSpec(SWIM_2300M_PRESET.spec));
    const second = decodeWorkoutBytes(encodeWorkoutSpec(SWIM_2300M_PRESET.spec));
    const upperUuidV4 = /^[0-9A-F]{8}-[0-9A-F]{4}-4[0-9A-F]{3}-[89AB][0-9A-F]{3}-[0-9A-F]{12}$/;
    assert.match(first.referenceId ?? "", upperUuidV4);
    assert.match(second.referenceId ?? "", upperUuidV4);
    assert.notEqual(first.referenceId, second.referenceId);
  });
});

describe("formatting and filename helpers", () => {
  test("slugifies workout names safely", () => {
    assert.equal(workoutFilename("2300m swim"), "2300m-swim.workout");
    assert.equal(workoutFilename("Home Workout · Café!"), "home-workout-cafe.workout");
    assert.equal(workoutFilename("   "), "workout.workout");
  });

  test("formats durations, goals, and alerts cleanly", () => {
    assert.equal(formatDuration(45), "45s");
    assert.equal(formatDuration(180), "3m");
    assert.equal(formatDuration(135), "2m 15s");
    assert.equal(formatDuration(3665), "1h 1m 5s");
    assert.equal(formatGoal({ type: "distance", value: 200, unit: "meters" }), "200 m");
    assert.equal(
      formatGoal({
        type: "poolSwimDistanceWithTime",
        distance: 100,
        distanceUnit: "meters",
        time: 2,
        timeUnit: "minutes",
      }),
      "100 m / 2 min",
    );
    assert.equal(formatAlert({ type: "heartRateZone", zone: 3 }), "HR zone 3");
    assert.equal(
      formatAlert({ type: "powerRange", min: 200, max: 240, unit: "watts", metric: "average" }),
      "power 200–240 W avg",
    );
  });
});
