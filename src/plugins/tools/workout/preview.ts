// Pure summary, formatting, and Apple compatibility notice helpers for workout previews.

import { getActivityCompatibility, type SupportedActivity } from "./compatibility.ts";
import type { AlertSpec, DistanceUnit, GoalSpec, SpeedUnit, TimeUnit, WorkoutSpec, WorkoutStepSpec } from "./schema.ts";

export interface WorkoutSummary {
  totalDistanceMeters: number;
  formattedDistance: string | null;
  totalTimedSeconds: number;
  workTimedSeconds: number;
  recoveryTimedSeconds: number;
  formattedDuration: string | null;
  openStepCount: number;
  totalStepCount: number;
  blockCount: number;
  usesStepLabels: boolean;
  usesSendOffGoal: boolean;
  notices: string[];
}

const METERS_PER_UNIT: Record<DistanceUnit, number> = {
  meters: 1,
  kilometers: 1000,
  yards: 0.9144,
  feet: 0.3048,
  miles: 1609.344,
};

const SECONDS_PER_UNIT: Record<TimeUnit, number> = {
  seconds: 1,
  minutes: 60,
  hours: 3600,
};

const DISTANCE_UNIT_SHORT: Record<DistanceUnit, string> = {
  meters: "m",
  kilometers: "km",
  yards: "yd",
  feet: "ft",
  miles: "mi",
};

const TIME_UNIT_SHORT: Record<TimeUnit, string> = {
  seconds: "s",
  minutes: "min",
  hours: "h",
};

const SPEED_UNIT_SHORT: Record<SpeedUnit, string> = {
  metersPerSecond: "m/s",
  kilometersPerHour: "km/h",
  milesPerHour: "mph",
};

function formatNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(2)));
}

export function distanceToMeters(value: number, unit: DistanceUnit): number {
  return value * METERS_PER_UNIT[unit];
}

export function durationToSeconds(value: number, unit: TimeUnit): number {
  return value * SECONDS_PER_UNIT[unit];
}

export function formatDuration(totalSeconds: number): string {
  const rounded = Math.round(totalSeconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const seconds = rounded % 60;

  if (hours > 0) {
    if (minutes === 0 && seconds === 0) {
      return `${hours}h`;
    }
    if (seconds === 0) {
      return `${hours}h ${minutes}m`;
    }
    return `${hours}h ${minutes}m ${seconds}s`;
  }
  if (minutes > 0) {
    return seconds === 0 ? `${minutes}m` : `${minutes}m ${seconds}s`;
  }
  return `${seconds}s`;
}

export function formatDistance(meters: number, activity: SupportedActivity): string {
  const roundedMeters = Math.round(meters);
  if (activity === "swimming" || Math.abs(meters) < 1000) {
    return `${roundedMeters} m`;
  }
  const km = meters / 1000;
  return `${formatNumber(km)} km`;
}

export function formatByteSize(byteLength: number): string {
  if (byteLength < 1024) {
    return `${byteLength} B`;
  }
  return `${(byteLength / 1024).toFixed(1)} KB`;
}

function assertUnreachable(value: never): never {
  throw new Error(`Unexpected value: ${String(value)}`);
}

export function formatGoal(goal: GoalSpec): string {
  switch (goal.type) {
    case "open":
      return "open";
    case "time":
      return `${formatNumber(goal.value)} ${TIME_UNIT_SHORT[goal.unit]}`;
    case "distance":
      return `${formatNumber(goal.value)} ${DISTANCE_UNIT_SHORT[goal.unit]}`;
    case "poolSwimDistanceWithTime":
      return `${formatNumber(goal.distance)} ${DISTANCE_UNIT_SHORT[goal.distanceUnit]} / ${formatNumber(goal.time)} ${TIME_UNIT_SHORT[goal.timeUnit]}`;
    default:
      return assertUnreachable(goal);
  }
}

export function formatAlert(alert: AlertSpec): string {
  switch (alert.type) {
    case "heartRateZone":
      return `HR zone ${alert.zone}`;
    case "heartRateRange":
      return `HR ${formatNumber(alert.min)}–${formatNumber(alert.max)} bpm`;
    case "speedThreshold": {
      const metric = alert.metric === "average" ? " avg" : "";
      return `speed ${formatNumber(alert.value)} ${SPEED_UNIT_SHORT[alert.unit]}${metric}`;
    }
    case "speedRange": {
      const metric = alert.metric === "average" ? " avg" : "";
      return `speed ${formatNumber(alert.min)}–${formatNumber(alert.max)} ${SPEED_UNIT_SHORT[alert.unit]}${metric}`;
    }
    case "powerZone":
      return `power zone ${alert.zone}`;
    case "powerThreshold": {
      const unit = alert.unit === "kilowatts" ? "kW" : "W";
      const metric = alert.metric === "average" ? " avg" : "";
      return `power ${formatNumber(alert.value)} ${unit}${metric}`;
    }
    case "powerRange": {
      const unit = alert.unit === "kilowatts" ? "kW" : "W";
      const metric = alert.metric === "average" ? " avg" : "";
      return `power ${formatNumber(alert.min)}–${formatNumber(alert.max)} ${unit}${metric}`;
    }
    case "cadenceThreshold":
      return `cadence ${formatNumber(alert.value)} /min`;
    case "cadenceRange":
      return `cadence ${formatNumber(alert.min)}–${formatNumber(alert.max)} /min`;
    default:
      return assertUnreachable(alert);
  }
}

interface Tally {
  totalDistanceMeters: number;
  totalTimedSeconds: number;
  workTimedSeconds: number;
  recoveryTimedSeconds: number;
  openStepCount: number;
  totalStepCount: number;
  usesStepLabels: boolean;
  usesSendOffGoal: boolean;
}

function accumulateStep(
  step: WorkoutStepSpec,
  multiplier: number,
  purpose: "work" | "recovery" | "other",
  tally: Tally,
): void {
  tally.totalStepCount += multiplier;
  if (step.label !== undefined && step.label.length > 0) {
    tally.usesStepLabels = true;
  }

  switch (step.goal.type) {
    case "open": {
      tally.openStepCount += multiplier;
      break;
    }
    case "time": {
      const seconds = durationToSeconds(step.goal.value, step.goal.unit) * multiplier;
      tally.totalTimedSeconds += seconds;
      if (purpose === "work") {
        tally.workTimedSeconds += seconds;
      } else if (purpose === "recovery") {
        tally.recoveryTimedSeconds += seconds;
      }
      break;
    }
    case "distance": {
      tally.totalDistanceMeters += distanceToMeters(step.goal.value, step.goal.unit) * multiplier;
      break;
    }
    case "poolSwimDistanceWithTime": {
      tally.usesSendOffGoal = true;
      tally.totalDistanceMeters += distanceToMeters(step.goal.distance, step.goal.distanceUnit) * multiplier;
      const seconds = durationToSeconds(step.goal.time, step.goal.timeUnit) * multiplier;
      tally.totalTimedSeconds += seconds;
      if (purpose === "work") {
        tally.workTimedSeconds += seconds;
      } else if (purpose === "recovery") {
        tally.recoveryTimedSeconds += seconds;
      }
      break;
    }
  }
}

export function summarizeWorkout(spec: WorkoutSpec): WorkoutSummary {
  const tally: Tally = {
    totalDistanceMeters: 0,
    totalTimedSeconds: 0,
    workTimedSeconds: 0,
    recoveryTimedSeconds: 0,
    openStepCount: 0,
    totalStepCount: 0,
    usesStepLabels: false,
    usesSendOffGoal: false,
  };

  if (spec.warmup !== undefined) {
    accumulateStep(spec.warmup, 1, "other", tally);
  }
  for (const block of spec.blocks) {
    for (const step of block.steps) {
      accumulateStep(step, block.iterations, step.purpose, tally);
    }
  }
  if (spec.cooldown !== undefined) {
    accumulateStep(spec.cooldown, 1, "other", tally);
  }

  const notices: string[] = [...getActivityCompatibility(spec.activity).notes];
  if (tally.usesStepLabels || tally.usesSendOffGoal) {
    const features: string[] = [];
    if (tally.usesStepLabels) {
      features.push("custom step labels");
    }
    if (tally.usesSendOffGoal) {
      features.push("pool swim send-off goals");
    }
    notices.unshift(`${features.join(" and ")} require iOS 18+ / watchOS 11+.`);
  }

  return {
    totalDistanceMeters: tally.totalDistanceMeters,
    formattedDistance: tally.totalDistanceMeters > 0 ? formatDistance(tally.totalDistanceMeters, spec.activity) : null,
    totalTimedSeconds: tally.totalTimedSeconds,
    workTimedSeconds: tally.workTimedSeconds,
    recoveryTimedSeconds: tally.recoveryTimedSeconds,
    formattedDuration: tally.totalTimedSeconds > 0 ? formatDuration(tally.totalTimedSeconds) : null,
    openStepCount: tally.openStepCount,
    totalStepCount: tally.totalStepCount,
    blockCount: spec.blocks.length,
    usesStepLabels: tally.usesStepLabels,
    usesSendOffGoal: tally.usesSendOffGoal,
    notices,
  };
}
