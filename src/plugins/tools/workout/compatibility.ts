// Native Apple Workout app CustomWorkout compatibility matrix.
// Cross-referenced with Apple WorkoutKit documentation (https://developer.apple.com/documentation/workoutkit)
// and javierferrersb/dotworkout (MIT, Copyright (c) 2026 Javier Ferrer Sánchez-Barcaiztegui,
// https://github.com/javierferrersb/dotworkout).

export const SUPPORTED_ACTIVITIES = [
  "swimming",
  "running",
  "cycling",
  "walking",
  "hiking",
  "rowing",
  "highIntensityIntervalTraining",
  "elliptical",
  "stairClimbing",
  "crossTraining",
  "functionalStrengthTraining",
  "traditionalStrengthTraining",
  "coreTraining",
  "yoga",
] as const;

export type SupportedActivity = (typeof SUPPORTED_ACTIVITIES)[number];

export const SUPPORTED_LOCATIONS = ["outdoor", "indoor"] as const;

export type SupportedLocation = (typeof SUPPORTED_LOCATIONS)[number];

export const SUPPORTED_GOAL_TYPES = ["open", "time", "distance", "poolSwimDistanceWithTime"] as const;

export type SupportedGoalType = (typeof SUPPORTED_GOAL_TYPES)[number];

export const SUPPORTED_ALERT_TYPES = [
  "heartRateZone",
  "heartRateRange",
  "speedThreshold",
  "speedRange",
  "powerZone",
  "powerThreshold",
  "powerRange",
  "cadenceThreshold",
  "cadenceRange",
] as const;

export type SupportedAlertType = (typeof SUPPORTED_ALERT_TYPES)[number];

export interface LocationCapabilities {
  goals: readonly SupportedGoalType[];
  alerts: readonly SupportedAlertType[];
}

export interface ActivityCompatibility {
  activity: SupportedActivity;
  label: string;
  locations: readonly SupportedLocation[];
  defaultLocation: SupportedLocation;
  capabilities: Partial<Record<SupportedLocation, LocationCapabilities>>;
  notes: readonly string[];
}

const HR_ALERTS: readonly SupportedAlertType[] = ["heartRateZone", "heartRateRange"];
const HR_SPEED_ALERTS: readonly SupportedAlertType[] = [
  "heartRateZone",
  "heartRateRange",
  "speedThreshold",
  "speedRange",
];
const HR_CADENCE_POWER_ALERTS: readonly SupportedAlertType[] = [
  "heartRateZone",
  "heartRateRange",
  "cadenceThreshold",
  "cadenceRange",
  "powerZone",
  "powerThreshold",
  "powerRange",
];
const ALL_ALERTS: readonly SupportedAlertType[] = [
  "heartRateZone",
  "heartRateRange",
  "speedThreshold",
  "speedRange",
  "cadenceThreshold",
  "cadenceRange",
  "powerZone",
  "powerThreshold",
  "powerRange",
];

const TIME_OPEN_GOALS: readonly SupportedGoalType[] = ["time", "open"];
const DISTANCE_TIME_OPEN_GOALS: readonly SupportedGoalType[] = ["distance", "time", "open"];
const SWIM_GOALS: readonly SupportedGoalType[] = ["distance", "time", "open", "poolSwimDistanceWithTime"];

const STRENGTH_REPS_NOTE =
  "Apple WorkoutKit has no automatic reps or weights tracking — use open or time goals and put exercise, reps, or load cues in step labels.";

export const ACTIVITY_COMPATIBILITY: Record<SupportedActivity, ActivityCompatibility> = {
  swimming: {
    activity: "swimming",
    label: "swimming",
    locations: ["outdoor"],
    defaultLocation: "outdoor",
    capabilities: {
      outdoor: {
        goals: SWIM_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [
      'Apple\'s Workout app encodes pool swims with location "outdoor".',
      "Pool length is not stored in .workout files — Apple Watch prompts for it when starting the swim.",
      "There is no stroke field in WorkoutKit; put stroke or drill cues in each step's label.",
    ],
  },
  running: {
    activity: "running",
    label: "running",
    locations: ["outdoor", "indoor"],
    defaultLocation: "outdoor",
    capabilities: {
      outdoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: ALL_ALERTS,
      },
      indoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: HR_SPEED_ALERTS,
      },
    },
    notes: ["Outdoor runs support speed, cadence, and power alerts; indoor runs support heart rate and speed alerts."],
  },
  cycling: {
    activity: "cycling",
    label: "cycling",
    locations: ["outdoor", "indoor"],
    defaultLocation: "outdoor",
    capabilities: {
      outdoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: ALL_ALERTS,
      },
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_CADENCE_POWER_ALERTS,
      },
    },
    notes: ["Indoor cycling supports time and open goals (no distance goals or speed alerts)."],
  },
  walking: {
    activity: "walking",
    label: "walking",
    locations: ["outdoor", "indoor"],
    defaultLocation: "outdoor",
    capabilities: {
      outdoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
      indoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  hiking: {
    activity: "hiking",
    label: "hiking",
    locations: ["outdoor"],
    defaultLocation: "outdoor",
    capabilities: {
      outdoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  rowing: {
    activity: "rowing",
    label: "rowing",
    locations: ["outdoor", "indoor"],
    defaultLocation: "indoor",
    capabilities: {
      outdoor: {
        goals: DISTANCE_TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: ["Indoor rowing supports time and open goals only; outdoor rowing also supports distance goals."],
  },
  highIntensityIntervalTraining: {
    activity: "highIntensityIntervalTraining",
    label: "hiit",
    locations: ["indoor", "outdoor"],
    defaultLocation: "indoor",
    capabilities: {
      outdoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  elliptical: {
    activity: "elliptical",
    label: "elliptical",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  stairClimbing: {
    activity: "stairClimbing",
    label: "stair climbing",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  crossTraining: {
    activity: "crossTraining",
    label: "cross training",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  functionalStrengthTraining: {
    activity: "functionalStrengthTraining",
    label: "functional strength",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [STRENGTH_REPS_NOTE],
  },
  traditionalStrengthTraining: {
    activity: "traditionalStrengthTraining",
    label: "traditional strength",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [STRENGTH_REPS_NOTE],
  },
  coreTraining: {
    activity: "coreTraining",
    label: "core training",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
  yoga: {
    activity: "yoga",
    label: "yoga",
    locations: ["indoor"],
    defaultLocation: "indoor",
    capabilities: {
      indoor: {
        goals: TIME_OPEN_GOALS,
        alerts: HR_ALERTS,
      },
    },
    notes: [],
  },
};

export function isSupportedActivity(value: string): value is SupportedActivity {
  return Object.hasOwn(ACTIVITY_COMPATIBILITY, value);
}

export function isSupportedLocation(value: string): value is SupportedLocation {
  return value === "outdoor" || value === "indoor";
}

export function getActivityCompatibility(activity: SupportedActivity): ActivityCompatibility {
  return ACTIVITY_COMPATIBILITY[activity];
}

export function getLocationCapabilities(
  activity: SupportedActivity,
  location: SupportedLocation,
): LocationCapabilities | undefined {
  return ACTIVITY_COMPATIBILITY[activity].capabilities[location];
}

export function isGoalAllowed(
  activity: SupportedActivity,
  location: SupportedLocation,
  goalType: SupportedGoalType,
): boolean {
  const caps = getLocationCapabilities(activity, location);
  return caps !== undefined && caps.goals.includes(goalType);
}

export function isAlertAllowed(
  activity: SupportedActivity,
  location: SupportedLocation,
  alertType: SupportedAlertType,
): boolean {
  const caps = getLocationCapabilities(activity, location);
  return caps !== undefined && caps.alerts.includes(alertType);
}

export function formatAlertFamilies(alerts: readonly SupportedAlertType[]): string[] {
  const families: string[] = [];
  if (alerts.some(alert => alert.startsWith("heartRate"))) {
    families.push("heart rate");
  }
  if (alerts.some(alert => alert.startsWith("speed"))) {
    families.push("speed / pace");
  }
  if (alerts.some(alert => alert.startsWith("cadence"))) {
    families.push("cadence");
  }
  if (alerts.some(alert => alert.startsWith("power"))) {
    families.push("power");
  }
  return families;
}
