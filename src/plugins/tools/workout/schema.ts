// Structured JSON schema and validator for Apple Fitness CustomWorkout (.workout) specs.
// Compatibility rules cross-referenced with Apple WorkoutKit docs and javierferrersb/dotworkout (MIT).

import {
  getActivityCompatibility,
  getLocationCapabilities,
  isSupportedActivity,
  isSupportedLocation,
  SUPPORTED_ACTIVITIES,
  type SupportedActivity,
  type SupportedAlertType,
  type SupportedGoalType,
  type SupportedLocation,
} from "./compatibility.ts";

export type TimeUnit = "seconds" | "minutes" | "hours";
export type DistanceUnit = "meters" | "kilometers" | "yards" | "feet" | "miles";
export type SwimDistanceUnit = "meters" | "yards";
export type SwimTimeUnit = "seconds" | "minutes";
export type SpeedUnit = "metersPerSecond" | "kilometersPerHour" | "milesPerHour";
export type PowerUnit = "watts" | "kilowatts";
export type AlertMetric = "current" | "average";
export type IntervalPurpose = "work" | "recovery";

export interface OpenGoalSpec {
  type: "open";
}

export interface TimeGoalSpec {
  type: "time";
  value: number;
  unit: TimeUnit;
}

export interface DistanceGoalSpec {
  type: "distance";
  value: number;
  unit: DistanceUnit;
}

export interface PoolSwimDistanceWithTimeGoalSpec {
  type: "poolSwimDistanceWithTime";
  distance: number;
  distanceUnit: SwimDistanceUnit;
  time: number;
  timeUnit: SwimTimeUnit;
}

export type GoalSpec = OpenGoalSpec | TimeGoalSpec | DistanceGoalSpec | PoolSwimDistanceWithTimeGoalSpec;

export interface HeartRateZoneAlertSpec {
  type: "heartRateZone";
  zone: 1 | 2 | 3 | 4 | 5;
}

export interface HeartRateRangeAlertSpec {
  type: "heartRateRange";
  min: number;
  max: number;
}

export interface SpeedThresholdAlertSpec {
  type: "speedThreshold";
  value: number;
  unit: SpeedUnit;
  metric?: AlertMetric;
}

export interface SpeedRangeAlertSpec {
  type: "speedRange";
  min: number;
  max: number;
  unit: SpeedUnit;
  metric?: AlertMetric;
}

export interface PowerZoneAlertSpec {
  type: "powerZone";
  zone: number;
}

export interface PowerThresholdAlertSpec {
  type: "powerThreshold";
  value: number;
  unit: PowerUnit;
  metric?: AlertMetric;
}

export interface PowerRangeAlertSpec {
  type: "powerRange";
  min: number;
  max: number;
  unit: PowerUnit;
  metric?: AlertMetric;
}

export interface CadenceThresholdAlertSpec {
  type: "cadenceThreshold";
  value: number;
}

export interface CadenceRangeAlertSpec {
  type: "cadenceRange";
  min: number;
  max: number;
}

export type AlertSpec =
  | HeartRateZoneAlertSpec
  | HeartRateRangeAlertSpec
  | SpeedThresholdAlertSpec
  | SpeedRangeAlertSpec
  | PowerZoneAlertSpec
  | PowerThresholdAlertSpec
  | PowerRangeAlertSpec
  | CadenceThresholdAlertSpec
  | CadenceRangeAlertSpec;

export interface WorkoutStepSpec {
  label?: string;
  goal: GoalSpec;
  alert?: AlertSpec;
}

export interface IntervalStepSpec extends WorkoutStepSpec {
  purpose: IntervalPurpose;
}

export interface IntervalBlockSpec {
  iterations: number;
  steps: IntervalStepSpec[];
}

export interface WorkoutSpec {
  name: string;
  activity: SupportedActivity;
  location: SupportedLocation;
  referenceId?: string;
  warmup?: WorkoutStepSpec;
  blocks: IntervalBlockSpec[];
  cooldown?: WorkoutStepSpec;
}

export interface ValidationIssue {
  path: string;
  message: string;
}

export interface ValidationSuccess {
  ok: true;
  spec: WorkoutSpec;
}

export interface ValidationFailure {
  ok: false;
  issues: ValidationIssue[];
}

export type ValidationResult = ValidationSuccess | ValidationFailure;

export const MAX_NAME_LENGTH = 200;
export const MAX_LABEL_LENGTH = 200;
export const MAX_BLOCKS = 50;
export const MAX_STEPS_PER_BLOCK = 50;
export const MAX_TOTAL_EXPANDED_STEPS = 500;

const TIME_UNITS: readonly TimeUnit[] = ["seconds", "minutes", "hours"];
const DISTANCE_UNITS: readonly DistanceUnit[] = ["meters", "kilometers", "yards", "feet", "miles"];
const SWIM_DISTANCE_UNITS: readonly SwimDistanceUnit[] = ["meters", "yards"];
const SWIM_TIME_UNITS: readonly SwimTimeUnit[] = ["seconds", "minutes"];
const SPEED_UNITS: readonly SpeedUnit[] = ["metersPerSecond", "kilometersPerHour", "milesPerHour"];
const POWER_UNITS: readonly PowerUnit[] = ["watts", "kilowatts"];
const ALERT_METRICS: readonly AlertMetric[] = ["current", "average"];

const TOP_LEVEL_KEYS = new Set(["name", "activity", "location", "referenceId", "warmup", "blocks", "cooldown"]);
const BLOCK_KEYS = new Set(["iterations", "steps"]);
const STEP_KEYS = new Set(["label", "goal", "alert"]);
const INTERVAL_STEP_KEYS = new Set(["purpose", "label", "goal", "alert"]);
const STRENGTH_DISALLOWED_KEYS = new Set(["reps", "weight", "weights"]);
const NESTED_BLOCK_KEYS = new Set(["blocks", "repeats", "steps"]);

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPositiveFinite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function isOneOf<T extends string>(value: unknown, allowed: readonly T[]): value is T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value);
}

function rejectUnknownKeys(
  record: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  path: string,
  issues: ValidationIssue[],
  kind: "top" | "block" | "step" | "goal" | "alert",
): void {
  for (const key of Object.keys(record)) {
    if (allowed.has(key)) {
      continue;
    }
    if (kind === "step" && STRENGTH_DISALLOWED_KEYS.has(key)) {
      issues.push({
        path: `${path}.${key}`,
        message:
          'Apple WorkoutKit .workout files do not have automatic reps or weights fields — put them in "label" with an "open" or "time" goal.',
      });
      continue;
    }
    if ((kind === "step" || kind === "block") && NESTED_BLOCK_KEYS.has(key)) {
      issues.push({
        path: `${path}.${key}`,
        message: "Apple WorkoutKit only supports flat interval blocks — nested blocks or repeats are not allowed.",
      });
      continue;
    }
    issues.push({
      path: `${path}.${key}`,
      message: `Unknown property "${key}". Allowed keys: ${[...allowed].join(", ")}.`,
    });
  }
}

function validateGoal(
  raw: unknown,
  path: string,
  activity: SupportedActivity | undefined,
  location: SupportedLocation | undefined,
  issues: ValidationIssue[],
): GoalSpec | undefined {
  if (!isRecord(raw)) {
    issues.push({ path, message: 'Goal must be an object with a "type" field.' });
    return undefined;
  }

  const rawType = raw["type"];
  if (rawType === "energy") {
    issues.push({
      path: `${path}.type`,
      message:
        'Apple WorkoutKit rejects "energy" goals inside CustomWorkout steps. Use "time", "distance", or "open" instead.',
    });
    return undefined;
  }

  if (rawType !== "open" && rawType !== "time" && rawType !== "distance" && rawType !== "poolSwimDistanceWithTime") {
    issues.push({
      path: `${path}.type`,
      message: 'Goal type must be one of "open", "time", "distance", or "poolSwimDistanceWithTime".',
    });
    return undefined;
  }

  const goalType: SupportedGoalType = rawType;
  if (activity !== undefined && location !== undefined) {
    const caps = getLocationCapabilities(activity, location);
    if (caps !== undefined && !caps.goals.includes(goalType)) {
      issues.push({
        path: `${path}.type`,
        message: `Goal "${goalType}" is not supported for ${activity} (${location}). Allowed goals: ${caps.goals.join(", ")}.`,
      });
    }
  }

  switch (goalType) {
    case "open": {
      rejectUnknownKeys(raw, new Set(["type"]), path, issues, "goal");
      return { type: "open" };
    }
    case "time": {
      rejectUnknownKeys(raw, new Set(["type", "value", "unit"]), path, issues, "goal");
      const value = raw["value"];
      const unit = raw["unit"];
      let valid = true;
      if (!isPositiveFinite(value)) {
        issues.push({ path: `${path}.value`, message: "Time goal value must be a finite number greater than 0." });
        valid = false;
      }
      if (!isOneOf(unit, TIME_UNITS)) {
        issues.push({ path: `${path}.unit`, message: `Time goal unit must be one of: ${TIME_UNITS.join(", ")}.` });
        valid = false;
      }
      if (!valid || !isPositiveFinite(value) || !isOneOf(unit, TIME_UNITS)) {
        return undefined;
      }
      return { type: "time", value, unit };
    }
    case "distance": {
      rejectUnknownKeys(raw, new Set(["type", "value", "unit"]), path, issues, "goal");
      const value = raw["value"];
      const unit = raw["unit"];
      let valid = true;
      if (!isPositiveFinite(value)) {
        issues.push({ path: `${path}.value`, message: "Distance goal value must be a finite number greater than 0." });
        valid = false;
      }
      if (!isOneOf(unit, DISTANCE_UNITS)) {
        issues.push({
          path: `${path}.unit`,
          message: `Distance goal unit must be one of: ${DISTANCE_UNITS.join(", ")}.`,
        });
        valid = false;
      }
      if (!valid || !isPositiveFinite(value) || !isOneOf(unit, DISTANCE_UNITS)) {
        return undefined;
      }
      return { type: "distance", value, unit };
    }
    case "poolSwimDistanceWithTime": {
      rejectUnknownKeys(raw, new Set(["type", "distance", "distanceUnit", "time", "timeUnit"]), path, issues, "goal");
      const distance = raw["distance"];
      const distanceUnit = raw["distanceUnit"];
      const time = raw["time"];
      const timeUnit = raw["timeUnit"];
      let valid = true;
      if (!isPositiveFinite(distance)) {
        issues.push({
          path: `${path}.distance`,
          message: "Send-off distance must be a finite number greater than 0.",
        });
        valid = false;
      }
      if (!isOneOf(distanceUnit, SWIM_DISTANCE_UNITS)) {
        issues.push({
          path: `${path}.distanceUnit`,
          message: `Send-off distanceUnit must be one of: ${SWIM_DISTANCE_UNITS.join(", ")}.`,
        });
        valid = false;
      }
      if (!isPositiveFinite(time)) {
        issues.push({ path: `${path}.time`, message: "Send-off time must be a finite number greater than 0." });
        valid = false;
      }
      if (!isOneOf(timeUnit, SWIM_TIME_UNITS)) {
        issues.push({
          path: `${path}.timeUnit`,
          message: `Send-off timeUnit must be one of: ${SWIM_TIME_UNITS.join(", ")}.`,
        });
        valid = false;
      }
      if (
        !valid ||
        !isPositiveFinite(distance) ||
        !isOneOf(distanceUnit, SWIM_DISTANCE_UNITS) ||
        !isPositiveFinite(time) ||
        !isOneOf(timeUnit, SWIM_TIME_UNITS)
      ) {
        return undefined;
      }
      return { type: "poolSwimDistanceWithTime", distance, distanceUnit, time, timeUnit };
    }
    default:
      return undefined;
  }
}

function validateOptionalMetric(
  rawMetric: unknown,
  path: string,
  issues: ValidationIssue[],
): { valid: true; metric: AlertMetric | undefined } | { valid: false } {
  if (rawMetric === undefined) {
    return { valid: true, metric: undefined };
  }
  if (!isOneOf(rawMetric, ALERT_METRICS)) {
    issues.push({ path, message: `Alert metric must be one of: ${ALERT_METRICS.join(", ")}.` });
    return { valid: false };
  }
  return { valid: true, metric: rawMetric };
}

function validateAlert(
  raw: unknown,
  path: string,
  activity: SupportedActivity | undefined,
  location: SupportedLocation | undefined,
  issues: ValidationIssue[],
): AlertSpec | undefined {
  if (!isRecord(raw)) {
    issues.push({ path, message: 'Alert must be an object with a "type" field.' });
    return undefined;
  }

  const rawType = raw["type"];
  if (
    rawType !== "heartRateZone" &&
    rawType !== "heartRateRange" &&
    rawType !== "speedThreshold" &&
    rawType !== "speedRange" &&
    rawType !== "powerZone" &&
    rawType !== "powerThreshold" &&
    rawType !== "powerRange" &&
    rawType !== "cadenceThreshold" &&
    rawType !== "cadenceRange"
  ) {
    issues.push({
      path: `${path}.type`,
      message:
        'Alert type must be one of "heartRateZone", "heartRateRange", "speedThreshold", "speedRange", "powerZone", "powerThreshold", "powerRange", "cadenceThreshold", or "cadenceRange".',
    });
    return undefined;
  }

  const alertType: SupportedAlertType = rawType;
  if (activity !== undefined && location !== undefined) {
    const caps = getLocationCapabilities(activity, location);
    if (caps !== undefined && !caps.alerts.includes(alertType)) {
      issues.push({
        path: `${path}.type`,
        message: `Alert "${alertType}" is not supported for ${activity} (${location}). Allowed alerts: ${caps.alerts.join(", ")}.`,
      });
    }
  }

  switch (alertType) {
    case "heartRateZone": {
      rejectUnknownKeys(raw, new Set(["type", "zone"]), path, issues, "alert");
      const zone = raw["zone"];
      if (zone !== 1 && zone !== 2 && zone !== 3 && zone !== 4 && zone !== 5) {
        issues.push({ path: `${path}.zone`, message: "Heart rate zone must be an integer between 1 and 5." });
        return undefined;
      }
      return { type: "heartRateZone", zone };
    }
    case "heartRateRange": {
      rejectUnknownKeys(raw, new Set(["type", "min", "max"]), path, issues, "alert");
      const min = raw["min"];
      const max = raw["max"];
      let valid = true;
      if (!isPositiveFinite(min)) {
        issues.push({ path: `${path}.min`, message: "Heart rate range min must be a finite number greater than 0." });
        valid = false;
      }
      if (!isPositiveFinite(max)) {
        issues.push({ path: `${path}.max`, message: "Heart rate range max must be a finite number greater than 0." });
        valid = false;
      }
      if (isPositiveFinite(min) && isPositiveFinite(max) && min > max) {
        issues.push({ path, message: "Heart rate range min must be less than or equal to max." });
        valid = false;
      }
      if (!valid || !isPositiveFinite(min) || !isPositiveFinite(max)) {
        return undefined;
      }
      return { type: "heartRateRange", min, max };
    }
    case "speedThreshold": {
      rejectUnknownKeys(raw, new Set(["type", "value", "unit", "metric"]), path, issues, "alert");
      const value = raw["value"];
      const unit = raw["unit"];
      const metricResult = validateOptionalMetric(raw["metric"], `${path}.metric`, issues);
      let valid = metricResult.valid;
      if (!isPositiveFinite(value)) {
        issues.push({
          path: `${path}.value`,
          message: "Speed threshold value must be a finite number greater than 0.",
        });
        valid = false;
      }
      if (!isOneOf(unit, SPEED_UNITS)) {
        issues.push({ path: `${path}.unit`, message: `Speed unit must be one of: ${SPEED_UNITS.join(", ")}.` });
        valid = false;
      }
      if (!valid || !metricResult.valid || !isPositiveFinite(value) || !isOneOf(unit, SPEED_UNITS)) {
        return undefined;
      }
      return metricResult.metric === undefined
        ? { type: "speedThreshold", value, unit }
        : { type: "speedThreshold", value, unit, metric: metricResult.metric };
    }
    case "speedRange": {
      rejectUnknownKeys(raw, new Set(["type", "min", "max", "unit", "metric"]), path, issues, "alert");
      const min = raw["min"];
      const max = raw["max"];
      const unit = raw["unit"];
      const metricResult = validateOptionalMetric(raw["metric"], `${path}.metric`, issues);
      let valid = metricResult.valid;
      if (!isPositiveFinite(min)) {
        issues.push({ path: `${path}.min`, message: "Speed range min must be a finite number greater than 0." });
        valid = false;
      }
      if (!isPositiveFinite(max)) {
        issues.push({ path: `${path}.max`, message: "Speed range max must be a finite number greater than 0." });
        valid = false;
      }
      if (isPositiveFinite(min) && isPositiveFinite(max) && min > max) {
        issues.push({ path, message: "Speed range min must be less than or equal to max." });
        valid = false;
      }
      if (!isOneOf(unit, SPEED_UNITS)) {
        issues.push({ path: `${path}.unit`, message: `Speed unit must be one of: ${SPEED_UNITS.join(", ")}.` });
        valid = false;
      }
      if (
        !valid ||
        !metricResult.valid ||
        !isPositiveFinite(min) ||
        !isPositiveFinite(max) ||
        !isOneOf(unit, SPEED_UNITS)
      ) {
        return undefined;
      }
      return metricResult.metric === undefined
        ? { type: "speedRange", min, max, unit }
        : { type: "speedRange", min, max, unit, metric: metricResult.metric };
    }
    case "powerZone": {
      rejectUnknownKeys(raw, new Set(["type", "zone"]), path, issues, "alert");
      const zone = raw["zone"];
      if (typeof zone !== "number" || !Number.isInteger(zone) || zone < 1 || zone > 7) {
        issues.push({ path: `${path}.zone`, message: "Power zone must be an integer between 1 and 7." });
        return undefined;
      }
      return { type: "powerZone", zone };
    }
    case "powerThreshold": {
      rejectUnknownKeys(raw, new Set(["type", "value", "unit", "metric"]), path, issues, "alert");
      const value = raw["value"];
      const unit = raw["unit"];
      const metricResult = validateOptionalMetric(raw["metric"], `${path}.metric`, issues);
      let valid = metricResult.valid;
      if (!isPositiveFinite(value)) {
        issues.push({
          path: `${path}.value`,
          message: "Power threshold value must be a finite number greater than 0.",
        });
        valid = false;
      }
      if (!isOneOf(unit, POWER_UNITS)) {
        issues.push({ path: `${path}.unit`, message: `Power unit must be one of: ${POWER_UNITS.join(", ")}.` });
        valid = false;
      }
      if (!valid || !metricResult.valid || !isPositiveFinite(value) || !isOneOf(unit, POWER_UNITS)) {
        return undefined;
      }
      return metricResult.metric === undefined
        ? { type: "powerThreshold", value, unit }
        : { type: "powerThreshold", value, unit, metric: metricResult.metric };
    }
    case "powerRange": {
      rejectUnknownKeys(raw, new Set(["type", "min", "max", "unit", "metric"]), path, issues, "alert");
      const min = raw["min"];
      const max = raw["max"];
      const unit = raw["unit"];
      const metricResult = validateOptionalMetric(raw["metric"], `${path}.metric`, issues);
      let valid = metricResult.valid;
      if (!isPositiveFinite(min)) {
        issues.push({ path: `${path}.min`, message: "Power range min must be a finite number greater than 0." });
        valid = false;
      }
      if (!isPositiveFinite(max)) {
        issues.push({ path: `${path}.max`, message: "Power range max must be a finite number greater than 0." });
        valid = false;
      }
      if (isPositiveFinite(min) && isPositiveFinite(max) && min > max) {
        issues.push({ path, message: "Power range min must be less than or equal to max." });
        valid = false;
      }
      if (!isOneOf(unit, POWER_UNITS)) {
        issues.push({ path: `${path}.unit`, message: `Power unit must be one of: ${POWER_UNITS.join(", ")}.` });
        valid = false;
      }
      if (
        !valid ||
        !metricResult.valid ||
        !isPositiveFinite(min) ||
        !isPositiveFinite(max) ||
        !isOneOf(unit, POWER_UNITS)
      ) {
        return undefined;
      }
      return metricResult.metric === undefined
        ? { type: "powerRange", min, max, unit }
        : { type: "powerRange", min, max, unit, metric: metricResult.metric };
    }
    case "cadenceThreshold": {
      rejectUnknownKeys(raw, new Set(["type", "value"]), path, issues, "alert");
      const value = raw["value"];
      if (!isPositiveFinite(value)) {
        issues.push({
          path: `${path}.value`,
          message: "Cadence threshold value must be a finite number greater than 0.",
        });
        return undefined;
      }
      return { type: "cadenceThreshold", value };
    }
    case "cadenceRange": {
      rejectUnknownKeys(raw, new Set(["type", "min", "max"]), path, issues, "alert");
      const min = raw["min"];
      const max = raw["max"];
      let valid = true;
      if (!isPositiveFinite(min)) {
        issues.push({ path: `${path}.min`, message: "Cadence range min must be a finite number greater than 0." });
        valid = false;
      }
      if (!isPositiveFinite(max)) {
        issues.push({ path: `${path}.max`, message: "Cadence range max must be a finite number greater than 0." });
        valid = false;
      }
      if (isPositiveFinite(min) && isPositiveFinite(max) && min > max) {
        issues.push({ path, message: "Cadence range min must be less than or equal to max." });
        valid = false;
      }
      if (!valid || !isPositiveFinite(min) || !isPositiveFinite(max)) {
        return undefined;
      }
      return { type: "cadenceRange", min, max };
    }
    default:
      return undefined;
  }
}

function validateBaseStep(
  raw: unknown,
  path: string,
  allowedKeys: ReadonlySet<string>,
  activity: SupportedActivity | undefined,
  location: SupportedLocation | undefined,
  issues: ValidationIssue[],
): WorkoutStepSpec | undefined {
  if (!isRecord(raw)) {
    issues.push({ path, message: "Step must be an object." });
    return undefined;
  }

  rejectUnknownKeys(raw, allowedKeys, path, issues, "step");

  let label: string | undefined;
  if (raw["label"] !== undefined) {
    if (typeof raw["label"] !== "string" || raw["label"].trim().length === 0) {
      issues.push({ path: `${path}.label`, message: "Step label must be a non-empty string." });
    } else {
      const trimmed = raw["label"].trim();
      if (trimmed.length > MAX_LABEL_LENGTH) {
        issues.push({
          path: `${path}.label`,
          message: `Step label must be at most ${MAX_LABEL_LENGTH} characters.`,
        });
      } else {
        label = trimmed;
      }
    }
  }

  const goal = validateGoal(raw["goal"], `${path}.goal`, activity, location, issues);
  const alert =
    raw["alert"] === undefined ? undefined : validateAlert(raw["alert"], `${path}.alert`, activity, location, issues);

  if (goal === undefined) {
    return undefined;
  }

  const step: WorkoutStepSpec = { goal };
  if (label !== undefined) {
    step.label = label;
  }
  if (alert !== undefined) {
    step.alert = alert;
  }
  return step;
}

function validateIntervalStep(
  raw: unknown,
  path: string,
  activity: SupportedActivity | undefined,
  location: SupportedLocation | undefined,
  issues: ValidationIssue[],
): IntervalStepSpec | undefined {
  const base = validateBaseStep(raw, path, INTERVAL_STEP_KEYS, activity, location, issues);
  if (!isRecord(raw)) {
    return undefined;
  }
  const purpose = raw["purpose"];
  if (purpose !== "work" && purpose !== "recovery") {
    issues.push({ path: `${path}.purpose`, message: 'Interval step purpose must be "work" or "recovery".' });
    return undefined;
  }
  if (base === undefined) {
    return undefined;
  }
  return { ...base, purpose };
}

export function validateWorkoutSpec(input: unknown): ValidationResult {
  const issues: ValidationIssue[] = [];
  if (!isRecord(input)) {
    return {
      ok: false,
      issues: [{ path: "$", message: "Workout spec must be a JSON object." }],
    };
  }

  rejectUnknownKeys(input, TOP_LEVEL_KEYS, "$", issues, "top");

  let name = "";
  if (typeof input["name"] !== "string" || input["name"].trim().length === 0) {
    issues.push({ path: "$.name", message: "Workout name must be a non-empty string." });
  } else {
    const trimmed = input["name"].trim();
    if (trimmed.length > MAX_NAME_LENGTH) {
      issues.push({
        path: "$.name",
        message: `Workout name must be at most ${MAX_NAME_LENGTH} characters.`,
      });
    } else {
      name = trimmed;
    }
  }

  let activity: SupportedActivity | undefined;
  const rawActivity = input["activity"];
  if (typeof rawActivity !== "string" || !isSupportedActivity(rawActivity)) {
    issues.push({
      path: "$.activity",
      message: `Activity must be one of the 14 native CustomWorkout activities: ${SUPPORTED_ACTIVITIES.join(", ")}.`,
    });
  } else {
    activity = rawActivity;
  }

  let location: SupportedLocation | undefined;
  const rawLocation = input["location"];
  if (rawLocation === undefined) {
    if (activity !== undefined) {
      location = getActivityCompatibility(activity).defaultLocation;
    }
  } else if (typeof rawLocation !== "string" || !isSupportedLocation(rawLocation)) {
    issues.push({ path: "$.location", message: 'Location must be "outdoor" or "indoor".' });
  } else if (activity !== undefined) {
    const compat = getActivityCompatibility(activity);
    if (!compat.locations.includes(rawLocation)) {
      issues.push({
        path: "$.location",
        message: `Location "${rawLocation}" is not valid for ${activity}. Allowed: ${compat.locations.join(", ")}.`,
      });
    } else {
      location = rawLocation;
    }
  } else {
    location = rawLocation;
  }

  let referenceId: string | undefined;
  if (input["referenceId"] !== undefined) {
    if (typeof input["referenceId"] !== "string" || !UUID_PATTERN.test(input["referenceId"].trim())) {
      issues.push({
        path: "$.referenceId",
        message: "referenceId must be a valid UUID string (e.g. 550e8400-e29b-41d4-a716-446655440000).",
      });
    } else {
      referenceId = input["referenceId"].trim();
    }
  }

  const warmup =
    input["warmup"] === undefined
      ? undefined
      : validateBaseStep(input["warmup"], "$.warmup", STEP_KEYS, activity, location, issues);

  const blocks: IntervalBlockSpec[] = [];
  let exceededStructuralLimit = false;
  if (!Array.isArray(input["blocks"])) {
    issues.push({ path: "$.blocks", message: "blocks must be an array of interval blocks." });
  } else if (input["blocks"].length > MAX_BLOCKS) {
    exceededStructuralLimit = true;
    issues.push({
      path: "$.blocks",
      message: `Workout cannot have more than ${MAX_BLOCKS} blocks (got ${input["blocks"].length}).`,
    });
  } else {
    for (const [blockIndex, rawBlock] of input["blocks"].entries()) {
      const blockPath = `$.blocks[${blockIndex}]`;
      if (!isRecord(rawBlock)) {
        issues.push({ path: blockPath, message: "Each block must be an object with iterations and steps." });
        continue;
      }
      rejectUnknownKeys(rawBlock, BLOCK_KEYS, blockPath, issues, "block");

      const iterations = rawBlock["iterations"];
      if (typeof iterations !== "number" || !Number.isInteger(iterations) || iterations < 1 || iterations > 99) {
        issues.push({
          path: `${blockPath}.iterations`,
          message: "Block iterations must be an integer between 1 and 99.",
        });
      }

      const rawSteps = rawBlock["steps"];
      const steps: IntervalStepSpec[] = [];
      if (!Array.isArray(rawSteps) || rawSteps.length === 0) {
        issues.push({ path: `${blockPath}.steps`, message: "Each block must contain at least one step." });
      } else if (rawSteps.length > MAX_STEPS_PER_BLOCK) {
        exceededStructuralLimit = true;
        issues.push({
          path: `${blockPath}.steps`,
          message: `Each block cannot have more than ${MAX_STEPS_PER_BLOCK} steps (got ${rawSteps.length}).`,
        });
      } else {
        for (const [stepIndex, rawStep] of rawSteps.entries()) {
          const step = validateIntervalStep(rawStep, `${blockPath}.steps[${stepIndex}]`, activity, location, issues);
          if (step !== undefined) {
            steps.push(step);
          }
        }
      }

      if (typeof iterations === "number" && Number.isInteger(iterations) && iterations >= 1 && iterations <= 99) {
        blocks.push({ iterations, steps });
      }
    }
  }

  const cooldown =
    input["cooldown"] === undefined
      ? undefined
      : validateBaseStep(input["cooldown"], "$.cooldown", STEP_KEYS, activity, location, issues);

  const totalExpandedSteps =
    (warmup !== undefined ? 1 : 0) +
    (cooldown !== undefined ? 1 : 0) +
    blocks.reduce((sum, block) => sum + block.iterations * block.steps.length, 0);
  if (totalExpandedSteps > MAX_TOTAL_EXPANDED_STEPS) {
    issues.push({
      path: "$.blocks",
      message: `Workout exceeds the maximum of ${MAX_TOTAL_EXPANDED_STEPS} expanded steps (got ${totalExpandedSteps}).`,
    });
  }

  const hasAnyStep = warmup !== undefined || cooldown !== undefined || blocks.some(block => block.steps.length > 0);
  if (!hasAnyStep && Array.isArray(input["blocks"]) && !exceededStructuralLimit) {
    issues.push({
      path: "$.blocks",
      message: "Workout must contain at least one step (in warmup, blocks, or cooldown).",
    });
  }

  if (issues.length > 0 || activity === undefined || location === undefined) {
    return { ok: false, issues };
  }

  const spec: WorkoutSpec = { name, activity, location, blocks };
  if (referenceId !== undefined) {
    spec.referenceId = referenceId;
  }
  if (warmup !== undefined) {
    spec.warmup = warmup;
  }
  if (cooldown !== undefined) {
    spec.cooldown = cooldown;
  }
  return { ok: true, spec };
}

export function parseWorkoutJson(source: string): ValidationResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(source);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Invalid JSON syntax.";
    return {
      ok: false,
      issues: [{ path: "$", message: `JSON syntax error: ${detail}` }],
    };
  }
  return validateWorkoutSpec(parsed);
}

export const WORKOUT_JSON_SPEC_DOC = `{
  "name": "string (required)",
  "activity": "${SUPPORTED_ACTIVITIES.join(" | ")}",
  "location": "outdoor | indoor (optional; defaults per activity)",
  "referenceId": "uuid (optional)",
  "warmup": { "label": "optional string", "goal": Goal, "alert": Alert },
  "blocks": [
    {
      "iterations": 1..99,
      "steps": [
        { "purpose": "work | recovery", "label": "optional", "goal": Goal, "alert": Alert }
      ]
    }
  ],
  "cooldown": { "label": "optional string", "goal": Goal, "alert": Alert }
}

// Goals:
//   { "type": "open" }
//   { "type": "time", "value": 45, "unit": "seconds" | "minutes" | "hours" }
//   { "type": "distance", "value": 400, "unit": "meters" | "kilometers" | "yards" | "feet" | "miles" }
//   { "type": "poolSwimDistanceWithTime", "distance": 100, "distanceUnit": "meters" | "yards", "time": 2, "timeUnit": "seconds" | "minutes" }
//
// Alerts:
//   { "type": "heartRateZone", "zone": 1..5 }
//   { "type": "heartRateRange", "min": 135, "max": 155 }
//   { "type": "speedThreshold", "value": 12, "unit": "metersPerSecond" | "kilometersPerHour" | "milesPerHour", "metric": "current" | "average" }
//   { "type": "speedRange", "min": 11, "max": 13, "unit": "metersPerSecond" | "kilometersPerHour" | "milesPerHour", "metric": "current" | "average" }
//   { "type": "powerZone", "zone": 1..7 }
//   { "type": "powerThreshold", "value": 240, "unit": "watts" | "kilowatts", "metric": "current" | "average" }
//   { "type": "powerRange", "min": 210, "max": 250, "unit": "watts" | "kilowatts", "metric": "current" | "average" }
//   { "type": "cadenceThreshold", "value": 175 }
//   { "type": "cadenceRange", "min": 85, "max": 95 }`;
