// Browser UI controller for /tools/workout/.
// Purely client-side and in-memory: zero network calls, zero browser storage, zero HealthKit access.
// Binary encoding powered by @bibixx/workoutkit (MIT, Copyright (c) 2026 Bartosz Legięć).

import { createWorkoutDownload, previewWorkoutByteLength } from "./codec.ts";
import {
  formatAlertFamilies,
  getActivityCompatibility,
  getLocationCapabilities,
  isSupportedActivity,
  isSupportedLocation,
  SUPPORTED_ACTIVITIES,
  type SupportedActivity,
  type SupportedLocation,
} from "./compatibility.ts";
import { formatPresetJson, SWIM_2300M_PRESET, WORKOUT_PRESETS, type WorkoutPreset } from "./presets.ts";
import { formatAlert, formatByteSize, formatGoal, summarizeWorkout } from "./preview.ts";
import { parseWorkoutJson, WORKOUT_JSON_SPEC_DOC, type WorkoutSpec, type WorkoutStepSpec } from "./schema.ts";

interface WorkoutElements {
  presetBar: HTMLElement;
  activitySelect: HTMLSelectElement;
  locationSelect: HTMLSelectElement;
  compatSummary: HTMLElement;
  editor: HTMLTextAreaElement;
  formatBtn: HTMLButtonElement;
  copyJsonBtn: HTMLButtonElement;
  errorList: HTMLUListElement;
  previewName: HTMLElement;
  previewMeta: HTMLElement;
  downloadBtn: HTMLButtonElement;
  statsStrip: HTMLElement;
  stepList: HTMLElement;
  noticeList: HTMLUListElement;
  status: HTMLElement;
  copySpecBtn: HTMLButtonElement;
}

function queryElement<T extends Element>(root: ParentNode, selector: string, ctor: new () => T): T | null {
  const el = root.querySelector(selector);
  return el instanceof ctor ? el : null;
}

function getElements(): WorkoutElements | null {
  const presetBar = queryElement(document, "#presetBar", HTMLElement);
  const activitySelect = queryElement(document, "#activitySelect", HTMLSelectElement);
  const locationSelect = queryElement(document, "#locationSelect", HTMLSelectElement);
  const compatSummary = queryElement(document, "#compatSummary", HTMLElement);
  const editor = queryElement(document, "#jsonEditor", HTMLTextAreaElement);
  const formatBtn = queryElement(document, "#formatBtn", HTMLButtonElement);
  const copyJsonBtn = queryElement(document, "#copyJsonBtn", HTMLButtonElement);
  const errorList = queryElement(document, "#errorList", HTMLUListElement);
  const previewName = queryElement(document, "#previewName", HTMLElement);
  const previewMeta = queryElement(document, "#previewMeta", HTMLElement);
  const downloadBtn = queryElement(document, "#downloadBtn", HTMLButtonElement);
  const statsStrip = queryElement(document, "#statsStrip", HTMLElement);
  const stepList = queryElement(document, "#stepList", HTMLElement);
  const noticeList = queryElement(document, "#noticeList", HTMLUListElement);
  const status = queryElement(document, "#status", HTMLElement);
  const copySpecBtn = queryElement(document, "#copySpecBtn", HTMLButtonElement);

  if (
    presetBar === null ||
    activitySelect === null ||
    locationSelect === null ||
    compatSummary === null ||
    editor === null ||
    formatBtn === null ||
    copyJsonBtn === null ||
    errorList === null ||
    previewName === null ||
    previewMeta === null ||
    downloadBtn === null ||
    statsStrip === null ||
    stepList === null ||
    noticeList === null ||
    status === null ||
    copySpecBtn === null
  ) {
    return null;
  }

  return {
    presetBar,
    activitySelect,
    locationSelect,
    compatSummary,
    editor,
    formatBtn,
    copyJsonBtn,
    errorList,
    previewName,
    previewMeta,
    downloadBtn,
    statsStrip,
    stepList,
    noticeList,
    status,
    copySpecBtn,
  };
}

function createStatTile(label: string, value: string): HTMLElement {
  const tile = document.createElement("div");
  tile.className = "wk-stat";
  const labelEl = document.createElement("span");
  labelEl.className = "wk-stat-label";
  labelEl.textContent = label;
  const valueEl = document.createElement("span");
  valueEl.className = "wk-stat-value";
  valueEl.textContent = value;
  tile.append(labelEl, valueEl);
  return tile;
}

function createStepRow(
  badgeText: string,
  badgeKind: "work" | "recovery" | "phase",
  step: WorkoutStepSpec,
): HTMLLIElement {
  const item = document.createElement("li");
  item.className = "wk-step-row";

  const main = document.createElement("div");
  main.className = "wk-step-main";

  const badge = document.createElement("span");
  badge.className = `wk-badge ${badgeKind}`;
  badge.textContent = badgeText;
  main.append(badge);

  if (step.label !== undefined && step.label.length > 0) {
    const label = document.createElement("span");
    label.className = "wk-step-label";
    label.textContent = step.label;
    main.append(label);
  }

  const metrics = document.createElement("div");
  metrics.className = "wk-step-metrics";

  const goalPill = document.createElement("span");
  goalPill.className = "wk-goal-pill";
  goalPill.textContent = formatGoal(step.goal);
  metrics.append(goalPill);

  if (step.alert !== undefined) {
    const alertPill = document.createElement("span");
    alertPill.className = "wk-alert-pill";
    alertPill.textContent = formatAlert(step.alert);
    metrics.append(alertPill);
  }

  item.append(main, metrics);
  return item;
}

function createPhaseCard(phaseLabel: string, step: WorkoutStepSpec): HTMLElement {
  const card = document.createElement("div");
  card.className = "wk-block";
  const list = document.createElement("ul");
  list.className = "wk-step-list";
  list.append(createStepRow(phaseLabel, "phase", step));
  card.append(list);
  return card;
}

function populateLocations(
  locationSelect: HTMLSelectElement,
  activity: SupportedActivity,
  preferred?: SupportedLocation,
): SupportedLocation {
  const compat = getActivityCompatibility(activity);
  const chosen: SupportedLocation =
    preferred !== undefined && compat.locations.includes(preferred) ? preferred : compat.defaultLocation;

  locationSelect.replaceChildren();
  for (const loc of compat.locations) {
    const option = document.createElement("option");
    option.value = loc;
    option.textContent = loc;
    locationSelect.append(option);
  }
  locationSelect.value = chosen;
  locationSelect.disabled = compat.locations.length <= 1;
  return chosen;
}

function renderCompatibilityBar(
  compatSummary: HTMLElement,
  activity: SupportedActivity,
  location: SupportedLocation,
): void {
  const caps = getLocationCapabilities(activity, location);
  compatSummary.replaceChildren();
  if (caps === undefined) {
    return;
  }

  const goalsSpan = document.createElement("span");
  const goalsStrong = document.createElement("strong");
  goalsStrong.textContent = "goals: ";
  goalsSpan.append(goalsStrong, document.createTextNode(caps.goals.join(", ")));

  const alertsSpan = document.createElement("span");
  const alertsStrong = document.createElement("strong");
  alertsStrong.textContent = "alerts: ";
  alertsSpan.append(alertsStrong, document.createTextNode(formatAlertFamilies(caps.alerts).join(", ")));

  compatSummary.append(goalsSpan, alertsSpan);
}

async function copyText(text: string, button: HTMLButtonElement, idleLabel: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "copied";
    globalThis.setTimeout(() => {
      button.textContent = idleLabel;
    }, 1400);
  } catch {
    button.textContent = "copy failed";
    globalThis.setTimeout(() => {
      button.textContent = idleLabel;
    }, 1400);
  }
}

export function mountWorkoutTool(): void {
  const maybeEls = getElements();
  if (maybeEls === null) {
    return;
  }
  const els = maybeEls;

  let currentSpec: WorkoutSpec | null = null;
  let activePresetId: string | null = SWIM_2300M_PRESET.id;

  // Populate activity selector with all 14 validated activities.
  els.activitySelect.replaceChildren();
  for (const activity of SUPPORTED_ACTIVITIES) {
    const compat = getActivityCompatibility(activity);
    const option = document.createElement("option");
    option.value = activity;
    option.textContent = compat.label;
    els.activitySelect.append(option);
  }

  // Render preset buttons.
  const presetButtons = new Map<string, HTMLButtonElement>();
  for (const preset of WORKOUT_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "wk-pill-btn";
    btn.textContent = preset.label;
    btn.dataset["preset"] = preset.id;
    btn.setAttribute("aria-pressed", String(preset.id === activePresetId));
    btn.addEventListener("click", () => {
      loadPreset(preset);
    });
    presetButtons.set(preset.id, btn);
    els.presetBar.append(btn);
  }

  function syncPresetButtons(): void {
    for (const [id, btn] of presetButtons.entries()) {
      btn.setAttribute("aria-pressed", String(id === activePresetId));
    }
  }

  function renderValidPreview(spec: WorkoutSpec): void {
    const summary = summarizeWorkout(spec);
    const previewByteLength = previewWorkoutByteLength(spec);

    els.previewName.textContent = spec.name;
    const compat = getActivityCompatibility(spec.activity);
    els.previewMeta.textContent = `${compat.label} · ${spec.location}`;

    els.statsStrip.replaceChildren();
    if (summary.formattedDistance !== null) {
      els.statsStrip.append(createStatTile("distance", summary.formattedDistance));
    }
    if (summary.formattedDuration !== null) {
      els.statsStrip.append(createStatTile("timed", summary.formattedDuration));
    }
    if (summary.openStepCount > 0) {
      els.statsStrip.append(createStatTile("open steps", String(summary.openStepCount)));
    }
    els.statsStrip.append(createStatTile("steps", `${summary.totalStepCount} · ${summary.blockCount} blk`));
    els.statsStrip.append(createStatTile(".workout", formatByteSize(previewByteLength)));

    els.stepList.replaceChildren();
    if (spec.warmup !== undefined) {
      els.stepList.append(createPhaseCard("warmup", spec.warmup));
    }
    for (const [index, block] of spec.blocks.entries()) {
      const card = document.createElement("div");
      card.className = "wk-block";

      const head = document.createElement("div");
      head.className = "wk-block-head";
      const repeatPill = document.createElement("span");
      repeatPill.className = "wk-repeat-pill";
      repeatPill.textContent = `${block.iterations}×`;
      const blockMeta = document.createElement("span");
      blockMeta.textContent = `block ${index + 1} · ${block.steps.length} ${block.steps.length === 1 ? "step" : "steps"}`;
      head.append(repeatPill, blockMeta);

      const list = document.createElement("ul");
      list.className = "wk-step-list";
      for (const step of block.steps) {
        list.append(createStepRow(step.purpose, step.purpose, step));
      }

      card.append(head, list);
      els.stepList.append(card);
    }
    if (spec.cooldown !== undefined) {
      els.stepList.append(createPhaseCard("cooldown", spec.cooldown));
    }

    els.noticeList.replaceChildren();
    if (summary.notices.length > 0) {
      for (const notice of summary.notices) {
        const li = document.createElement("li");
        li.textContent = notice;
        els.noticeList.append(li);
      }
      els.noticeList.hidden = false;
    } else {
      els.noticeList.hidden = true;
    }
  }

  function renderInvalidPreview(): void {
    els.previewName.textContent = "fix validation issues";
    els.previewMeta.textContent = "download disabled until json is valid";
    els.statsStrip.replaceChildren();
    els.noticeList.replaceChildren();
    els.noticeList.hidden = true;

    const empty = document.createElement("div");
    empty.className = "wk-empty-preview";
    empty.textContent = "Resolve the validation messages in the editor to preview and export a .workout file.";
    els.stepList.replaceChildren(empty);
  }

  function validateAndRender(): void {
    const result = parseWorkoutJson(els.editor.value);
    els.status.textContent = "";

    if (result.ok) {
      currentSpec = result.spec;
      els.editor.removeAttribute("aria-invalid");
      els.errorList.replaceChildren();
      els.errorList.hidden = true;
      els.downloadBtn.disabled = false;

      els.activitySelect.value = result.spec.activity;
      const loc = populateLocations(els.locationSelect, result.spec.activity, result.spec.location);
      renderCompatibilityBar(els.compatSummary, result.spec.activity, loc);
      renderValidPreview(result.spec);
      return;
    }

    currentSpec = null;
    els.editor.setAttribute("aria-invalid", "true");
    els.downloadBtn.disabled = true;
    els.errorList.replaceChildren();
    for (const issue of result.issues) {
      const li = document.createElement("li");
      li.className = "wk-error-item";
      const pathSpan = document.createElement("span");
      pathSpan.className = "wk-error-path";
      pathSpan.textContent = issue.path;
      li.append(pathSpan, document.createTextNode(issue.message));
      els.errorList.append(li);
    }
    els.errorList.hidden = false;

    // Keep selector bar aligned if activity/location are recognizable even when another field failed.
    const currentActivity = els.activitySelect.value;
    if (isSupportedActivity(currentActivity)) {
      const rawLoc = els.locationSelect.value;
      const loc = populateLocations(
        els.locationSelect,
        currentActivity,
        isSupportedLocation(rawLoc) ? rawLoc : undefined,
      );
      renderCompatibilityBar(els.compatSummary, currentActivity, loc);
    }
    renderInvalidPreview();
  }

  function updateJsonActivityLocation(activity: SupportedActivity, location: SupportedLocation): void {
    activePresetId = null;
    syncPresetButtons();
    try {
      const parsed: unknown = JSON.parse(els.editor.value);
      if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
        const updated: Record<string, unknown> = { ...Object.fromEntries(Object.entries(parsed)), activity, location };
        els.editor.value = `${JSON.stringify(updated, null, 2)}\n`;
      }
    } catch {
      // Leave invalid JSON untouched so the user does not lose their draft.
    }
    validateAndRender();
  }

  function loadPreset(preset: WorkoutPreset): void {
    activePresetId = preset.id;
    syncPresetButtons();
    els.editor.value = formatPresetJson(preset);
    validateAndRender();
  }

  els.activitySelect.addEventListener("change", () => {
    const selected = els.activitySelect.value;
    if (!isSupportedActivity(selected)) {
      return;
    }
    const previousLoc = els.locationSelect.value;
    const nextLoc = populateLocations(
      els.locationSelect,
      selected,
      isSupportedLocation(previousLoc) ? previousLoc : undefined,
    );
    renderCompatibilityBar(els.compatSummary, selected, nextLoc);
    updateJsonActivityLocation(selected, nextLoc);
  });

  els.locationSelect.addEventListener("change", () => {
    const selectedActivity = els.activitySelect.value;
    const selectedLocation = els.locationSelect.value;
    if (!isSupportedActivity(selectedActivity) || !isSupportedLocation(selectedLocation)) {
      return;
    }
    renderCompatibilityBar(els.compatSummary, selectedActivity, selectedLocation);
    updateJsonActivityLocation(selectedActivity, selectedLocation);
  });

  els.editor.addEventListener("input", () => {
    activePresetId = null;
    syncPresetButtons();
    validateAndRender();
  });

  els.formatBtn.addEventListener("click", () => {
    try {
      const parsed: unknown = JSON.parse(els.editor.value);
      els.editor.value = `${JSON.stringify(parsed, null, 2)}\n`;
      validateAndRender();
      els.status.textContent = "formatted json";
    } catch {
      validateAndRender();
    }
  });

  els.copyJsonBtn.addEventListener("click", () => {
    void copyText(els.editor.value, els.copyJsonBtn, "copy json");
  });

  els.copySpecBtn.addEventListener("click", () => {
    void copyText(WORKOUT_JSON_SPEC_DOC, els.copySpecBtn, "copy spec");
  });

  els.downloadBtn.addEventListener("click", () => {
    if (currentSpec === null) {
      return;
    }
    const { filename, blob, bytes } = createWorkoutDownload(currentSpec);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    globalThis.setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 1000);
    els.status.textContent = `downloaded ${filename} (${formatByteSize(bytes.byteLength)})`;
  });

  // Load default preset on initial render.
  loadPreset(SWIM_2300M_PRESET);
}
