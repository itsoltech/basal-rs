import type { Cascade, DecisionResponse } from "./index.js";

// Python 3.0.5 returns exactly two fields. Any other shape could be a partial review policy,
// even if both version and policy are missing.
function isUpstreamCascade(value: Cascade | undefined): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== 2) return false;
  const { below, escalated } = value;
  const threshold = (p: number) => Number.isFinite(p) && p > 0 && p <= 1;
  return Array.isArray(escalated) && escalated.every(id => typeof id === "string")
    && (Array.isArray(below) ? below.length >= 2 && below.every(threshold) : threshold(below));
}

// Direct QuestionSpec.read calls have no trusted policy. Check for native keys even when
// their values are malformed. Python also reports answered_by, level and model.
export function requiresRawDecision(response: DecisionResponse, id?: string): boolean {
  if ((Object.hasOwn(response, "cascade") && !isUpstreamCascade(response.cascade))
      || (response.usage && Object.hasOwn(response.usage, "cascade_calls"))) return true;
  const marked = (answer: unknown) => !!answer && typeof answer === "object"
    && ("automated" in answer || "routing_reason" in answer);
  const routed = (trace: unknown) => !!trace && typeof trace === "object" && "routing_threshold" in trace;
  if (id !== undefined) return marked(response.answers?.[id]) || routed(response.trace?.[id]);
  return Object.values(response.answers ?? {}).some(marked) || Object.values(response.trace ?? {}).some(routed);
}
