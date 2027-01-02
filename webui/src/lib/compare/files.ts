import { downloadBlob } from "../download";
import type { CalibrationSpec, CompareSpec, CalibrationReport, ComparisonReport } from "../types";
import { casesProblem, strengths } from "./study";

export type StudyInput =
  | { mode: "replies"; spec: CompareSpec }
  | { mode: "calibrate"; spec: CalibrationSpec };

export function downloadStudy(doc: CompareSpec | CalibrationSpec | ComparisonReport | CalibrationReport): void {
  const spec = "spec" in doc ? doc.spec : doc;
  const name = "cases" in spec ? "calibration" : "comparison";
  const blob = new Blob([JSON.stringify(doc, null, 2) + "\n"], { type: "application/json" });
  downloadBlob(blob, `drowse-${name}-${"spec" in doc ? "report" : "setup"}.json`);
}

// The application/json script is inert, but its closing tag still matters to
// the HTML parser. Never interpolate data into executable code or HTML.
const MARKER = "__DROWSE_STUDY_DATA__";
export function reportDocument(template: string, report: ComparisonReport | CalibrationReport, blind = false): string {
  if (blind) {
    if (!("replies" in report) || !template.includes('<div id="viewer">')) throw new Error("Blind review unavailable.");
    template = template.replace('<div id="viewer">', '<div id="viewer" data-blind>');
  }
  const parts = template.split(MARKER);
  if (parts.length !== 2) throw new Error("The offline report viewer is unavailable. Save JSON instead.");
  return parts[0] + JSON.stringify(report).replaceAll("<", "\\u003c") + parts[1];
}

export async function saveOffline(report: ComparisonReport | CalibrationReport, blind = false): Promise<void> {
  // One fixed, public build asset. No input, model name, token or API key goes into this request.
  const response = await fetch("/assets/drowse-report.html", { credentials: "omit", redirect: "error" });
  if (!response.ok) throw new Error("The offline report viewer is unavailable. Save JSON instead.");
  const blob = new Blob([reportDocument(await response.text(), report, blind)], { type: "text/html;charset=utf-8" });
  downloadBlob(blob, `drowse-${blind ? "blind-review" : "replies" in report ? "comparison" : "calibration"}.html`);
}

const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const text = (v: unknown, limit: number): v is string => typeof v === "string" && v.length <= limit && !!v.trim();
const optionalText = (v: unknown, limit: number) => v == null || text(v, limit);
const numeric = (v: unknown, low: number, high: number, whole = false) =>
  v === undefined || (typeof v === "number" && Number.isFinite(v) && v >= low && v <= high && (!whole || Number.isInteger(v)));

function fields(value: Record<string, unknown>, names: string[]): void {
  if (Object.keys(value).some(key => !names.includes(key))) throw new Error("This setup contains an unknown field.");
}

/** Only load the inputs. Never trust the report's scores, run a saved recipe on open,
 *  or send the file to the server. The engine validates it again when the user runs it. */
export function readSetup(source: string): StudyInput {
  let value: unknown;
  try { value = JSON.parse(source); }
  catch { throw new Error("Choose a JSON setup or report from Compare."); }
  if (object(value) && "spec" in value) {
    if (value.format_version !== 1) throw new Error("This report version is not supported.");
    value = value.spec;
  }
  if (!object(value) || !optionalText(value.instruction, 2048)) throw new Error("Invalid comparison setup.");
  if ("cases" in value) {
    fields(value, ["selector", "cases", "instruction", "alphas", "scan_bands", "min_gain", "max_drop", "min_advantage"]);
    if (!text(value.selector, 1024) || !Array.isArray(value.cases) || value.cases.length > 64 ||
        !numeric(value.min_gain, Number.MIN_VALUE, 1) || !numeric(value.max_drop, 0, 1) ||
        (value.min_advantage != null && (!value.instruction || !numeric(value.min_advantage, Number.MIN_VALUE, 1))) ||
        !(value.scan_bands === undefined || typeof value.scan_bands === "boolean") ||
        !(value.alphas === undefined || (Array.isArray(value.alphas) && value.alphas.every(Number.isFinite) && strengths(value.alphas.join(","))))) {
      throw new Error("Check the calibration selector, strength list and limits.");
    }
    for (const row of value.cases) {
      if (!object(row) || !(row.split === "tune" || row.split === "holdout") ||
          !(row.kind === "preserve" || row.kind === "target") || !text(row.prompt, 4096) ||
          !text(row.preferred, 256) || !text(row.other, 256)) throw new Error("Invalid calibration example.");
      fields(row, ["split", "kind", "prompt", "preferred", "other"]);
    }
    const spec = value as unknown as CalibrationSpec;
    const problem = casesProblem(spec.cases);
    if (problem) throw new Error(problem);
    return { mode: "calibrate", spec };
  }
  fields(value, ["prompt", "steering", "instruction", "max_tokens", "temperature", "seed", "raw", "trace"]);
  if (!text(value.prompt, 8192) || !optionalText(value.steering, 4096) || !(value.steering || value.instruction) ||
      !(value.trace === undefined || value.trace === "off" || (value.steering && (value.trace === "bands" || value.trace === "layers"))) ||
      !numeric(value.max_tokens, 1, 128, true) || !numeric(value.temperature, 0, 2) ||
      !numeric(value.seed, 0, 2147483647, true) || !(value.raw === undefined || typeof value.raw === "boolean")) {
    throw new Error("Check the prompt, recipe and sampling settings.");
  }
  return { mode: "replies", spec: value as unknown as CompareSpec };
}
