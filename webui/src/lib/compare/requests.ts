import type { CalibrationReport, ComparedReply, ComparisonReport } from "../types";
import { DEFAULT_REPLY_TOKENS } from "./study";

type Study = ComparisonReport | CalibrationReport;
export type Condition = ComparedReply["condition"];
export type Protocol = "openai" | "ollama" | "study";

export function requestConditions(report: Study): Condition[] {
  if ("replies" in report) return report.conditions;
  // Only the held-out winner is offered as a serving recipe.
  const choices: Condition[] = ["base"];
  if (report.selected !== null && report.outcome === "passed") choices.push("steered");
  if (report.spec.instruction) choices.push("prompted");
  return choices;
}

/** One serving request or the full isolated study. No runtime, origin, bearer
 *  or browser state is captured in the portable document. */
export function studyRequest(report: Study, protocol: Protocol, condition: Condition) {
  if (protocol === "study") {
    return { path: "/drowse/v1/verify/" + ("replies" in report ? "compare" : "calibrate"), body: report.spec };
  }
  if (!requestConditions(report).includes(condition)) throw new Error("Unavailable condition");
  const example = "replies" in report ? report.spec : {
    prompt: report.spec.cases.find(row => row.split === "tune" && row.kind === "target")!.prompt,
    instruction: report.spec.instruction,
    steering: report.selected === null ? null : report.candidates[report.selected].steering,
    raw: false,
  };
  const raw = !!example.raw;
  const prompt = condition === "prompted" ? `${example.instruction}\n\n${example.prompt}` : example.prompt;
  const input = raw ? { prompt } : { messages: [{ role: "user", content: prompt }] };
  // An explicit empty steering string clears a compatible route's standing recipe.
  const steering = condition === "steered" ? example.steering! : "";
  const { max_tokens = DEFAULT_REPLY_TOKENS, temperature = 0, seed = 0 } = "replies" in report ? report.spec : {};
  const shared = { model: report.model.model_id, ...input, stream: false };
  if (protocol === "ollama") {
    return {
      path: raw ? "/api/generate" : "/api/chat",
      body: { ...shared, ...(raw ? { raw: true } : {}), think: false,
              options: { temperature, top_p: 1, seed, num_predict: max_tokens, steer: steering } },
    };
  }
  return {
    path: raw ? "/v1/completions" : "/v1/chat/completions",
    body: { ...shared, thinking: false, temperature, top_p: 1, seed, max_tokens, steering },
  };
}

/** Only fixed endpoints occur in the command. JSON escapes newlines, and
 *  the quoted delimiter keeps even literal shell expansions inert. */
export function requestText(request: ReturnType<typeof studyRequest>, origin = "") {
  // A local dashboard can supply its own port. Never suggest forwarding
  // prompts to the site that happens to host an exported file.
  const local = /^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$/u.test(origin)
    ? origin : "http://127.0.0.1:8000";
  const json = JSON.stringify(request.body, null, 2).replace(/[\u2028\u2029\u202a-\u202e\u2066-\u2069]/gu,
    char => "\\u" + char.charCodeAt(0).toString(16));
  const curl = [
    `curl -sS '${local}${request.path}' \\`,
    "  -H 'Content-Type: application/json' \\",
    "  --data-binary @- <<'DROWSE_JSON'",
    json,
    "DROWSE_JSON",
  ].join("\n");
  return { json, curl };
}
