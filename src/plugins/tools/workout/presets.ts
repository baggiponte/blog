// Built-in synthetic presets for /tools/workout/.

import type { WorkoutSpec } from "./schema.ts";

export interface WorkoutPreset {
  id: string;
  label: string;
  spec: WorkoutSpec;
}

export const SWIM_2300M_PRESET: WorkoutPreset = {
  id: "swim-2300m",
  label: "2300m swim",
  spec: {
    name: "2300m swim",
    activity: "swimming",
    location: "outdoor",
    warmup: {
      label: "Warmup",
      goal: { type: "distance", value: 400, unit: "meters" },
    },
    blocks: [
      {
        iterations: 6,
        steps: [
          {
            purpose: "work",
            label: "Activation",
            goal: { type: "distance", value: 50, unit: "meters" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 15, unit: "seconds" },
          },
        ],
      },
      {
        iterations: 3,
        steps: [
          {
            purpose: "work",
            label: "200m SL",
            goal: { type: "distance", value: 200, unit: "meters" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 20, unit: "seconds" },
          },
          {
            purpose: "work",
            label: "100m IM",
            goal: { type: "distance", value: 100, unit: "meters" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 30, unit: "seconds" },
          },
        ],
      },
      {
        iterations: 4,
        steps: [
          {
            purpose: "work",
            label: "Sustained",
            goal: { type: "distance", value: 50, unit: "meters" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 20, unit: "seconds" },
          },
        ],
      },
      {
        iterations: 6,
        steps: [
          {
            purpose: "work",
            label: "Legs",
            goal: { type: "distance", value: 50, unit: "meters" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 15, unit: "seconds" },
          },
        ],
      },
    ],
    cooldown: {
      label: "Cooldown",
      goal: { type: "distance", value: 200, unit: "meters" },
    },
  },
};

export const HOME_WORKOUT_PRESET: WorkoutPreset = {
  id: "home-workout",
  label: "home workout",
  spec: {
    name: "home workout",
    activity: "functionalStrengthTraining",
    location: "indoor",
    warmup: {
      label: "Mobility warmup",
      goal: { type: "time", value: 3, unit: "minutes" },
    },
    blocks: [
      {
        iterations: 3,
        steps: [
          {
            purpose: "work",
            label: "Push-ups",
            goal: { type: "time", value: 40, unit: "seconds" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 20, unit: "seconds" },
          },
          {
            purpose: "work",
            label: "Air squats",
            goal: { type: "time", value: 40, unit: "seconds" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 20, unit: "seconds" },
          },
          {
            purpose: "work",
            label: "Hollow hold",
            goal: { type: "time", value: 40, unit: "seconds" },
          },
          {
            purpose: "recovery",
            label: "Set rest",
            goal: { type: "time", value: 60, unit: "seconds" },
          },
        ],
      },
      {
        iterations: 3,
        steps: [
          {
            purpose: "work",
            label: "Goblet squats · 12 reps",
            goal: { type: "open" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 60, unit: "seconds" },
          },
          {
            purpose: "work",
            label: "Rows · 12 reps / side",
            goal: { type: "open" },
          },
          {
            purpose: "recovery",
            label: "Rest",
            goal: { type: "time", value: 60, unit: "seconds" },
          },
        ],
      },
    ],
    cooldown: {
      label: "Stretching",
      goal: { type: "open" },
    },
  },
};

export const WORKOUT_PRESETS: readonly WorkoutPreset[] = [SWIM_2300M_PRESET, HOME_WORKOUT_PRESET];

export function formatPresetJson(preset: WorkoutPreset): string {
  return `${JSON.stringify(preset.spec, null, 2)}\n`;
}
