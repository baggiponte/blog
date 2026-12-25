// Binary .workout codec wrapper around @bibixx/workoutkit (MIT, Copyright (c) 2026 Bartosz Legięć,
// https://github.com/bibixx/workoutkit).

import {
  type Alert,
  Cadence,
  CadenceRangeAlert,
  CadenceThresholdAlert,
  Distance,
  DistanceGoal,
  Duration,
  type Goal,
  HeartRate,
  HeartRateRangeAlert,
  HeartRateZoneAlert,
  OpenGoal,
  PoolSwimDistanceWithTimeGoal,
  Power,
  PowerRangeAlert,
  PowerThresholdAlert,
  PowerZoneAlert,
  Speed,
  SpeedRangeAlert,
  SpeedThresholdAlert,
  Step,
  TimeGoal,
  WorkoutPlan,
} from "@bibixx/workoutkit";
import { decode } from "@bibixx/workoutkit/decode";
import { encode, toBlob } from "@bibixx/workoutkit/encode";

import type { AlertSpec, GoalSpec, SpeedUnit, WorkoutSpec, WorkoutStepSpec } from "./schema.ts";

function assertUnreachable(value: never): never {
  throw new Error(`Unexpected value: ${String(value)}`);
}

function toSpeed(value: number, unit: SpeedUnit): Speed {
  switch (unit) {
    case "metersPerSecond":
      return new Speed(new Distance(value, "meters"), new Duration(1, "seconds"));
    case "kilometersPerHour":
      return new Speed(new Distance(value, "kilometers"), new Duration(1, "hours"));
    case "milesPerHour":
      return new Speed(new Distance(value, "miles"), new Duration(1, "hours"));
    default:
      return assertUnreachable(unit);
  }
}

function toGoal(goal: GoalSpec): Goal {
  switch (goal.type) {
    case "open":
      return new OpenGoal();
    case "time":
      return new TimeGoal(new Duration(goal.value, goal.unit));
    case "distance":
      return new DistanceGoal(new Distance(goal.value, goal.unit));
    case "poolSwimDistanceWithTime":
      return new PoolSwimDistanceWithTimeGoal(
        new Distance(goal.distance, goal.distanceUnit),
        new Duration(goal.time, goal.timeUnit),
      );
    default:
      return assertUnreachable(goal);
  }
}

function toAlert(alert: AlertSpec): Alert {
  switch (alert.type) {
    case "heartRateZone":
      return new HeartRateZoneAlert(alert.zone);
    case "heartRateRange":
      return new HeartRateRangeAlert(new HeartRate(alert.min), new HeartRate(alert.max));
    case "speedThreshold":
      return new SpeedThresholdAlert(toSpeed(alert.value, alert.unit), alert.metric);
    case "speedRange":
      return new SpeedRangeAlert(toSpeed(alert.min, alert.unit), toSpeed(alert.max, alert.unit), alert.metric);
    case "powerZone":
      return new PowerZoneAlert(alert.zone);
    case "powerThreshold":
      return new PowerThresholdAlert(new Power(alert.value, alert.unit), alert.metric);
    case "powerRange":
      return new PowerRangeAlert(new Power(alert.min, alert.unit), new Power(alert.max, alert.unit), alert.metric);
    case "cadenceThreshold":
      return new CadenceThresholdAlert(new Cadence(alert.value));
    case "cadenceRange":
      return new CadenceRangeAlert(new Cadence(alert.min), new Cadence(alert.max));
    default:
      return assertUnreachable(alert);
  }
}

function toStep(step: WorkoutStepSpec): Step {
  const alert = step.alert === undefined ? undefined : toAlert(step.alert);
  return new Step(toGoal(step.goal), step.label, alert);
}

export function workoutFilename(name: string): string {
  const slug = name
    .normalize("NFKD")
    .replaceAll(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replaceAll(/[^a-z0-9]+/g, "-")
    .replaceAll(/^-+|-+$/g, "");
  return `${slug.length > 0 ? slug : "workout"}.workout`;
}

export const DETERMINISTIC_PREVIEW_REFERENCE_ID = "00000000-0000-4000-8000-000000000000";

export function buildWorkoutPlan(spec: WorkoutSpec, referenceId?: string): WorkoutPlan {
  const plan = new WorkoutPlan({
    referenceId: referenceId ?? spec.referenceId ?? crypto.randomUUID().toUpperCase(),
  });
  const custom = plan.asCustom({
    activity: spec.activity,
    location: spec.location,
    displayName: spec.name,
  });

  if (spec.warmup !== undefined) {
    custom.warmup = toStep(spec.warmup);
  }

  for (const blockSpec of spec.blocks) {
    const block = custom.addBlock(blockSpec.iterations);
    for (const stepSpec of blockSpec.steps) {
      const alert = stepSpec.alert === undefined ? undefined : toAlert(stepSpec.alert);
      block.addStep(stepSpec.purpose, toGoal(stepSpec.goal), stepSpec.label, alert);
    }
  }

  if (spec.cooldown !== undefined) {
    custom.cooldown = toStep(spec.cooldown);
  }

  return plan;
}

export function encodeWorkoutSpec(spec: WorkoutSpec, referenceId?: string): Uint8Array {
  return encode(buildWorkoutPlan(spec, referenceId));
}

export function previewWorkoutByteLength(spec: WorkoutSpec): number {
  return encodeWorkoutSpec(spec, spec.referenceId ?? DETERMINISTIC_PREVIEW_REFERENCE_ID).byteLength;
}

export function decodeWorkoutBytes(bytes: Uint8Array): WorkoutPlan {
  return decode(bytes);
}

export interface WorkoutDownload {
  filename: string;
  bytes: Uint8Array;
  blob: Blob;
}

export function createWorkoutDownload(spec: WorkoutSpec, referenceId?: string): WorkoutDownload {
  const plan = buildWorkoutPlan(spec, referenceId);
  const bytes = encode(plan);
  const blob = toBlob(plan);
  return {
    filename: workoutFilename(spec.name),
    bytes,
    blob,
  };
}
