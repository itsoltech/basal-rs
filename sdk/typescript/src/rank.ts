import type { AnswerAdditions, JsonValue } from "./index.js";

/** A list entry without a key uses its zero-based position as a string. */
export type RankCandidate = string | number | boolean | null | JsonValue[]
  | { key?: string | number; text: JsonValue; group?: JsonValue };
export type RankCandidates = Record<string, JsonValue> | readonly RankCandidate[];
export interface RankOptions {
  label?: string;
  list_title?: string | null;
  chunk?: number;
  top?: number;
  choice_instructions?: string;
  choice_context?: "auto" | "screen" | "shortlist";
  order?: "state_first" | "candidates_first";
  prior?: Record<string, number> | null;
  limit?: number;
}
export interface RankEntry {
  key: string;
  /** P(yes) times the prior weight, so this may exceed one. */
  score: number;
  yes?: number;
  choice?: number;
}
export interface RankAnswer extends AnswerAdditions {
  type: "rank";
  experimental: true;
  ranking: RankEntry[];
  top: string;
  candidates: number;
  requests: number;
}

function candidateKeys(candidates: RankCandidates | undefined): Set<string> {
  if (!candidates || typeof candidates !== "object") throw new TypeError("expected rank candidates");
  const keys = Array.isArray(candidates) ? candidates.map((item: RankCandidate, index) => {
    if (item === null || typeof item !== "object" || Array.isArray(item)) return String(index);
    if (!Object.hasOwn(item, "text")) throw new TypeError("rank candidate needs text");
    if (item.key === undefined) return String(index);
    if (typeof item.key !== "string" && !Number.isSafeInteger(item.key)) throw new TypeError("invalid rank key");
    return String(item.key);
  }) : Object.keys(candidates);
  const unique = new Set(keys);
  if (!keys.length || keys.length !== unique.size) throw new TypeError("rank requires candidates with unique keys");
  return unique;
}

export function rankFields(instructions: string, candidates: RankCandidates, options: RankOptions) {
  if (typeof instructions !== "string" || !instructions.includes("{candidate}")) {
    throw new TypeError("rank instructions must include {candidate}");
  }
  const keys = candidateKeys(candidates);
  const { label, list_title, choice_instructions, chunk, top, limit, order, choice_context, prior } = options;
  for (const value of [label, list_title ?? undefined, choice_instructions]) {
    if (value !== undefined && (typeof value !== "string" || !value.trim())) throw new TypeError("invalid rank text");
  }
  if (chunk !== undefined && (!Number.isSafeInteger(chunk) || chunk < 0 || chunk > 1000)) throw new TypeError("invalid chunk");
  if (top !== undefined && (!Number.isSafeInteger(top) || top < 0 || top === 1 || top > 255)) throw new TypeError("invalid top");
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) throw new TypeError("invalid limit");
  if (order !== undefined && !["state_first", "candidates_first"].includes(order)) throw new TypeError("invalid order");
  if (choice_context !== undefined && !["auto", "screen", "shortlist"].includes(choice_context)) {
    throw new TypeError("invalid choice_context");
  }
  if (prior != null) {
    if (typeof prior !== "object" || Array.isArray(prior)) throw new TypeError("invalid rank prior");
    for (const [key, weight] of Object.entries(prior)) {
      if (!keys.has(key) || !Number.isFinite(weight) || weight < 0) throw new TypeError("invalid rank prior weight");
    }
  }
  for (const key of Object.keys(options)) {
    if (!["label", "list_title", "choice_instructions", "chunk", "top", "limit", "order", "choice_context", "prior"].includes(key)) {
      throw new TypeError(`rank does not support ${key}`);
    }
  }
  return { ...options, candidates };
}

export function validateRank(answer: RankAnswer, candidates: RankCandidates | undefined, limit?: number): void {
  const keys = candidateKeys(candidates);
  if (answer.experimental !== true || answer.candidates !== keys.size ||
      !Number.isSafeInteger(answer.requests) || answer.requests < 1 ||
      !Array.isArray(answer.ranking) || answer.ranking.length !== Math.min(limit ?? keys.size, keys.size) ||
      answer.ranking[0]?.key !== answer.top) throw new TypeError("invalid rank answer");
  for (const entry of answer.ranking) {
    if (!entry || !keys.delete(entry.key) || !Number.isFinite(entry.score) || entry.score < 0) {
      throw new TypeError("invalid rank entry");
    }
    for (const p of [entry.yes, entry.choice]) {
      if (p !== undefined && (!Number.isFinite(p) || p < 0 || p > 1)) throw new TypeError("invalid rank probability");
    }
  }
}
