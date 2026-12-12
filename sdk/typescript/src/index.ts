import { buildRequest, isQuestionError, type QuestionSet, type TypedDecisionResponse, type DecisionOptions } from "./questions.js";
import { BasalError, BasalHTTPError, BasalProtocolError, BasalResponseTooLargeError, BasalTransportError } from "./errors.js";
import {
  createBody, idempotencyHeader, listPath, resourcePath, uploadForm, type Batch, type BatchList, type CreateBatchOptions,
  type CreateBatchRequest, type DeletedFile, type DownloadOptions, type FileList, type FileObject, type ListFilesOptions,
  type ListOptions, type RequestOptions, type TransferOptions, type UploadFileRequest,
} from "./batches.js";
import { Batches, Files } from "./resources.js";
import type { RankAnswer, RankCandidates, RankOptions } from "./rank.js";
import { mediaForm } from "./media.js";
import { requiresRawDecision } from "./routing.js";

export * from "./questions.js";
export { image, audio } from "./media.js";
export type { RankAnswer, RankCandidate, RankCandidates, RankEntry, RankOptions } from "./rank.js";
export * from "./errors.js";
export {
  batchInput, MAX_BATCH_INPUT_BYTES, MAX_BATCH_REQUESTS, parseBatchResults, TERMINAL_BATCH_STATUSES,
} from "./batches.js";
export { Batches, Files } from "./resources.js";
export type {
  Batch, BatchCreateCommonParams, BatchCreateFromFileParams, BatchCreateFromRequestsParams, BatchCreateOptions,
  BatchCreateParams, BatchErrorCode, BatchErrorEntry, BatchErrors, BatchInputLine, BatchList, BatchResultLine,
  BatchResultsOptions, BatchStatus, BatchWaitOptions,
  CreateBatchOptions, CreateBatchRequest, DeletedFile, DownloadOptions, ExpiresAfter, FileList, FileObject, FilePurpose,
  ListFilesOptions, ListOptions, ListPage, Metadata, RequestCounts, RequestOptions, TransferOptions, UploadContent,
  UploadFileRequest,
} from "./batches.js";
/** Native Basal wire types. Criterion order is significant; do not sort keys. */
export type JsonScalar = string | number | boolean | null;
export type JsonValue = JsonScalar | JsonValue[] | { [key: string]: JsonValue };
export type Calibration = "validated" | "unvalidated" | "text";
export type MultiObjective = "threshold" | "exact" | "iou" | "f1";
export interface MediaInput { type: "image" | "audio"; data: string }
export interface MediaUsage { images: number; audio: number; media_tokens: number; detail: "default" | "high" }
export interface ToolRanking { tool: string; probability: number }
export type ToolDefinition = Record<string, JsonValue>;
export type AskIf = Record<string, readonly JsonScalar[]>;
export interface ConditionalOptions {
  ask_if?: AskIf;
  depends_on?: readonly string[];
}
export interface Question extends ConditionalOptions, RankOptions {
  type?: "choice" | "noul" | "score" | "multi" | "act" | "tool" | "rank";
  candidates?: RankCandidates;
  instructions?: JsonValue;
  /** Lists of keys for choice, multi and choice-based act. Noul accepts optional true/false descriptions. */
  criteria?: Record<string, JsonValue> | JsonValue[] | null;
  levels?: Record<string, JsonValue> | JsonValue[];
  option_keys?: "show" | "hide";
  evidence?: boolean;
  threshold?: number;
  min?: number;
  max?: number;
  base?: "noul" | "choice";
  costs?: Record<string, number> | Record<string, Record<string, number>>;
  defer_action?: string;
  max_error?: number;
  coverage?: number;
  decision_rule?: string;
  objective?: MultiObjective;
  exclusive?: readonly JsonScalar[];
  fallback?: JsonScalar;
  fallback_threshold?: number;
  tools?: readonly ToolDefinition[];
  extra?: readonly ("answer_directly" | "ask_user" | "none")[];
  rank?: number;
  description_chars?: number;
  multi?: boolean;
}
export type ErrorMode = "request" | "per_question";
export interface DecisionRequest {
  state: JsonValue;
  questions: Record<string, Question>;
  model?: string;
  errors?: ErrorMode;
  trace?: boolean;
  think?: "off" | "auto" | "force";
  think_text?: boolean;
  early_exit?: string | null;
  lang?: "pl" | "en";
  media?: readonly MediaInput[];
  detail?: "default" | "high";
}
export interface OnlineDecisionRequest extends DecisionRequest {
  /** Sent as multipart parts. Each Blob or File needs an image or audio MIME type. */
  files?: readonly Blob[];
}
export interface EvidenceSpan { text: string; start: number; end: number; probability: number }
export interface QuestionTrace {
  action: "answer" | "abstain" | "defer" | "act" | "select" | "skip" | "error";
  reason: string;
  candidates?: JsonScalar[] | null;
  probabilities?: Record<string, number> | null;
  chosen?: JsonScalar | JsonScalar[];
  threshold?: number | null;
  /** Threshold applied by the answering level of a native review cascade. */
  routing_threshold?: number;
}
export interface QuestionError {
  type?: never;
  error: string;
  code: string;
  decision_rules_code?: string;
  trace?: QuestionTrace;
}
export interface DecisionInfo<K extends string = string> {
  key: K;
  index: number;
  method: "argmax" | "baseline" | "threshold" | "round";
  rule_id: string;
  rules_id: string | null;
  rules_sha256: string | null;
  probability: number;
  certification: "map" | "none";
  experimental: true;
}
/** Think calibration is independent of Calibration. Typed answers also carry their trace when available. */
export interface AnswerAdditions {
  think?: Record<string, JsonValue>;
  meta?: Record<string, JsonValue>;
  review?: boolean;
  trace?: QuestionTrace;
  /** Routing origin. The Python router can also use an LLM fallback. */
  answered_by?: "first" | "escalated" | "fallback";
  model?: string;
  level?: number;
}
// JSON object keys are strings even when list criteria contain numbers, booleans or null.
type NumberMap<K extends JsonScalar> = Record<K extends string ? K : string, number>;
interface BaseAnswer<K extends JsonScalar = string> extends AnswerAdditions { probabilities: NumberMap<K>; evidence?: EvidenceSpan[]; calibration?: Calibration }
interface PlainAnswer<K extends JsonScalar = string> extends BaseAnswer<K> {
  confidence: number;
  coverage?: number;
  answer_set?: K[];
  coverage_note?: string;
  abstain?: boolean;
  /** Only true together with abstain === false permits automation after checking the cascade. */
  automated?: boolean;
  routing_reason?: string;
  /** Explanation when no certificate applies. */
  max_error?: string;
}
export interface ChoiceAnswer<K extends JsonScalar = JsonScalar> extends PlainAnswer<K> { type: "choice"; choice: K }
export interface NoulAnswer extends PlainAnswer<"true" | "false"> { type: "noul"; noul: number; decision?: DecisionInfo<"true" | "false"> }
export interface ScoreAnswer extends PlainAnswer { type: "score"; score: number; legend: Record<string, string>; decision?: DecisionInfo }
export interface SelectionResult<K extends JsonScalar = JsonScalar> {
  threshold?: number; objective?: MultiObjective; expected_score?: number | null;
  constraints_applied?: {
    exclusive: K[];
    fallback: K | null;
    chosen: "labels" | "exclusive" | "fallback" | "empty";
    fallback_threshold?: number | null;
    fallback_threshold_source?: string;
  };
  set_confidence: number;
}
export interface MultiAnswer<K extends JsonScalar = JsonScalar> extends BaseAnswer<K>, SelectionResult<K> { type: "multi"; selected: K[] }
export interface SingleToolAnswer extends BaseAnswer {
  type: "tool"; multi?: false; tool: string | null; call: boolean; confidence: number;
  ranking?: ToolRanking[]; deferred?: boolean; refused?: string; max_error?: string;
}
export interface MultiToolAnswer extends BaseAnswer, SelectionResult<string> {
  type: "tool"; multi: true; tools: string[]; call: boolean; ranking?: ToolRanking[];
}
export type ToolAnswer = SingleToolAnswer | MultiToolAnswer;
export interface ActAnswer<K extends JsonScalar = JsonScalar, A extends JsonScalar = JsonScalar> extends BaseAnswer<K> {
  type: "act";
  action: A;
  answer: K;
  expected_costs: NumberMap<A>;
  confidence: number;
  calibration: Calibration;
  refused?: A;
  max_error?: string;
  deferred?: boolean;
}
/** Python router fallback when the external model supplies no log probabilities. */
export interface UnscoredFallback extends Omit<ChoiceAnswer, "probabilities" | "confidence"> {
  answered_by: "fallback";
  probabilities: null;
  confidence: null;
}
export type Answer = ChoiceAnswer | UnscoredFallback | NoulAnswer | ScoreAnswer | MultiAnswer | ActAnswer | ToolAnswer | RankAnswer;
export type QuestionResult = Answer | QuestionError | null;
export interface Usage {
  input_tokens: number;
  output_tokens: number;
  questions?: number;
  branches?: number;
  latency_ms?: number;
  longest_prompt_tokens?: number;
  second_order_branches?: number;
  media?: MediaUsage;
  lane?: string;
  truncated?: Record<string, JsonValue>;
  think_questions?: number;
  reasoning_tokens?: number;
  requests?: number;
  cascade_calls?: number;
  errors?: string[];
  skipped?: string[];
}
/** Python router 3.0.5. A single escalation threshold is a number. */
export interface UpstreamCascade {
  version?: never;
  below: number | number[];
  escalated: string[];
}
/** Native v1 review policy. Check the version and signature before using any answer. */
export interface ReviewCascade {
  version: 1;
  policy: "review";
  signature_sha256: string;
  below: number[];
  review_below: number;
  escalated: string[];
  human: string[];
  steps?: Record<string, JsonValue>[];
}
export type Cascade = UpstreamCascade | ReviewCascade;
export interface DecisionResponse {
  /** Physical model name or the selected cascade alias. */
  model: string;
  answers: Record<string, QuestionResult>;
  usage: Usage;
  trace?: Record<string, QuestionTrace>;
  cascade?: Cascade;
}
export interface CascadeRouter extends Record<string, JsonValue> {
  version: 1;
  policy: "review";
  levels: number;
  available: boolean;
  signature_sha256: string;
  deadline_ms: number;
  max_questions: 64;
}
export interface Capabilities {
  version: string;
  engine_version?: string;
  model: string;
  mode: string;
  endpoints: string[];
  question_types: string[];
  decisions_question_types?: string[];
  options: { min: number; max: number };
  request: {
    lang: string[];
    media: MediaInput["type"][];
    detail: string[];
    media_upload: ("base64" | "multipart")[];
    early_exit: string[];
    think: string[];
    evidence: boolean;
    coverage: number[];
    max_error: number[];
    trace: boolean[];
    errors: ErrorMode[];
    [field: string]: unknown;
  };
  limits: {
    rank_max_candidates: number;
    max_branches?: number;
    max_body_bytes?: number;
    max_prompt_bytes?: number;
    max_requests?: number;
    request_timeout_s?: number | null;
    context_tokens?: number | null;
    max_depth?: number;
    decisions_max_questions?: number;
    response_cache?: { max_bytes: number; ttl_s: number } | null;
    [field: string]: unknown;
  };
  state_cache?: { budget_bytes: number; disk: { budget_bytes: number } | null } | null;
  /** Use isCascadeRouter for native v1 review capabilities in mode "cascade". */
  router?: Record<string, JsonValue>;
  [field: string]: unknown;
}

/** Check the v1 router fields. The caller must still check the alias, mode, availability and pinned signature. */
export function isCascadeRouter(router: Capabilities["router"]): router is CascadeRouter {
  if (!router || typeof router !== "object" || Array.isArray(router)) return false;
  const { levels, deadline_ms, signature_sha256 } = router;
  return router.version === 1 && router.policy === "review" && router.max_questions === 64
    && typeof router.available === "boolean"
    && typeof levels === "number" && Number.isInteger(levels) && levels >= 2 && levels <= 4
    && typeof deadline_ms === "number" && Number.isInteger(deadline_ms) && deadline_ms >= 1 && deadline_ms <= 600_000
    && typeof signature_sha256 === "string" && /^[0-9a-f]{64}$/i.test(signature_sha256);
}

export interface ModelMetadata {
  name: string;
  description?: string;
  release_date?: string;
  mode?: string;
  early_exit?: string[];
  early_exit_default?: string;
  layout?: string;
  calibration_warning?: string;
  think?: Record<string, JsonValue>;
  prompt_format?: number;
  orders?: JsonValue;
  temperature_per_prim?: Record<string, number>;
  media?: MediaInput["type"][];
  certified?: Record<string, Record<string, number>>;
  context?: Record<string, JsonValue> | null;
  decision_rules?: Record<string, JsonValue> | null;
  revision?: string | null;
  model_files?: string | null;
  model_content?: string | null;
  model_weights?: string | null;
  varloop_passes?: number | null;
  varloop_exit_tau?: number | null;
  varloop_contrast_omega?: number | null;
  varloop_options?: Record<string, JsonValue> | null;
}
export interface CascadeMetadata {
  name: string;
  routes: string[];
  available: boolean;
  signature_sha256: string;
}
export interface ModelsResponse { models: ModelMetadata[]; cascades?: CascadeMetadata[] }

/** Web Fetch input accepted by browsers and server runtimes. */
export type RequestInput = string | URL | Request;
/** A transport adapter must honor signal/redirect and return a standard Web Response. */
export type Fetch = (input: RequestInput, init?: RequestInit) => Promise<Response>;
export interface BasalClientOptions {
  baseUrl?: string;
  /** Optional API key, sent as `Authorization: Bearer <key>` on every request. Opaque; never read from the environment. */
  apiKey?: string;
  timeoutMs?: number;
  maxResponseBytes?: number;
  /** Defaults to the runtime's native fetch; custom HTTP clients can supply a Fetch adapter. */
  fetch?: Fetch;
}

async function readBody(response: Response, limit: number, signal: AbortSignal): Promise<Uint8Array> {
  // Count bytes from the actual stream, including decompressed responses; never trust Content-Length alone.
  const reader = response.body?.getReader();
  if (!reader) return new Uint8Array();
  const cancel = () => { void reader.cancel().catch(() => {}); };
  signal.addEventListener("abort", cancel, { once: true });
  if (signal.aborted) cancel();
  const parts: Uint8Array[] = [];
  let bytes = 0;
  let complete = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) { complete = true; break; }
      bytes += value.byteLength;
      if (bytes > limit) {
        throw new BasalResponseTooLargeError(`Basal response exceeds ${limit} bytes`);
      }
      parts.push(value);
    }
  } finally {
    signal.removeEventListener("abort", cancel);
    // A read failure must also stop the underlying HTTP body, before releasing ownership.
    if (!complete) cancel();
    reader.releaseLock();
  }
  if (parts.length === 1) return parts[0]!;
  const out = new Uint8Array(bytes);
  let offset = 0;
  for (const part of parts) { out.set(part, offset); offset += part.byteLength; }
  return out;
}

/** One HTTP exchange. `json` is serialized; `body` is sent as is (multipart upload). */
interface Call {
  method: string;
  path: string;
  json?: unknown;
  /** A function creates a streamed body bound to the request's abort signal. */
  body?: Blob | FormData | ((signal: AbortSignal) => ReadableStream<Uint8Array>);
  headers?: Record<string, string>;
  signal?: AbortSignal | undefined;
  timeoutMs?: number | undefined;
  maxBytes?: number | undefined;
  /** Return the successful body as bytes, without decoding or JSON parsing. */
  bytes?: boolean;
}

function positiveTimeout(value: number, name: string): number {
  if (!Number.isFinite(value) || value <= 0 || value > 2_147_483_647) {
    throw new TypeError(`${name} must be positive and at most 2147483647`);
  }
  return value;
}
function byteLimit(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new TypeError(`${name} must be a positive safe integer`);
  return value;
}

function strings(value: unknown): boolean {
  return Array.isArray(value) && value.every(key => typeof key === "string");
}

function scalar(value: unknown): boolean {
  return value === null || typeof value === "string" || typeof value === "boolean" || Number.isFinite(value);
}

function validateTrace(trace: Record<string, QuestionTrace>): void {
  if (!trace || typeof trace !== "object" || Array.isArray(trace)) throw new TypeError("invalid trace");
  const probability = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;
  for (const {action, reason, candidates, chosen, threshold, probabilities} of Object.values(trace)) {
    if (!["answer", "abstain", "defer", "act", "select", "skip", "error"].includes(action)
        || typeof reason !== "string" || (candidates != null && !(Array.isArray(candidates) && candidates.every(scalar)))
        || (chosen !== undefined && !(Array.isArray(chosen) ? chosen.every(scalar) : scalar(chosen)))
        || (threshold != null && !probability(threshold))) throw new TypeError("invalid trace entry");
    if (probabilities != null && (typeof probabilities !== "object" || Array.isArray(probabilities)
        || !Object.values(probabilities).every(probability))) throw new TypeError("invalid trace probabilities");
  }
}

/** Reusable fetch client. Server root URL, optional proxy prefix, without /v1.
 * No automatic retries. AbortSignal cancels a request; timeout includes body reading.
 */
export class BasalClient {
  private readonly baseUrl: string;
  private readonly headers: Record<string, string>;
  private readonly timeoutMs: number;
  private readonly maxResponseBytes: number;
  private readonly fetch: Fetch;
  /** Files API under resource names: `create`, `retrieve`, `list`, `delete`, `content`. */
  readonly files: Files;
  /** Batch API under resource names, with `create({requests})`, `wait` and `results`. */
  readonly batches: Batches;

  constructor(options: BasalClientOptions = {}) {
    const url = new URL(options.baseUrl ?? "http://127.0.0.1:8000");
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.href.includes("?") || url.href.includes("#")) {
      throw new TypeError("baseUrl must be an HTTP(S) server URL without credentials, query or fragment");
    }
    if (url.protocol !== "https:" && !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) {
      throw new TypeError("baseUrl requires HTTPS or loopback HTTP (e.g. an SSH tunnel)");
    }
    this.baseUrl = url.href.replace(/\/+$/, "") + "/";
    this.timeoutMs = options.timeoutMs ?? 120_000;
    if (!Number.isFinite(this.timeoutMs) || this.timeoutMs <= 0 || this.timeoutMs > 2_147_483_647) {
      throw new TypeError("timeoutMs must be positive and at most 2147483647");
    }
    this.headers = { Accept: "application/json" };
    this.maxResponseBytes = options.maxResponseBytes ?? 8 * 1024 * 1024;
    if (!Number.isSafeInteger(this.maxResponseBytes) || this.maxResponseBytes <= 0) {
      throw new TypeError("maxResponseBytes must be a positive safe integer");
    }
    this.fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
    if (options.apiKey !== undefined) {
      if (!options.apiKey || /[\r\n]/.test(options.apiKey)) throw new TypeError("apiKey must be a nonempty, single-line token");
      this.headers.Authorization = `Bearer ${options.apiKey}`;
    }
    // Node's default inspection and JSON.stringify must not print the API key.
    Object.defineProperty(this, "headers", { enumerable: false });
    this.files = new Files(this);
    this.batches = new Batches(this);
  }

  private sendDecision(request: DecisionRequest, signal?: AbortSignal, files?: readonly Blob[]): Promise<DecisionResponse> {
    const payload = files === undefined || (Array.isArray(files) && !files.length)
      ? { json: request } : { body: mediaForm(request, files) };
    return this.call({ method: "POST", path: "v1/basal", signal, ...payload }) as Promise<DecisionResponse>;
  }

  private call(call: Call & { bytes: true }): Promise<Uint8Array>;
  private call(call: Call): Promise<object>;
  private async call(call: Call): Promise<object> {
    // Serialization and option errors are local input errors, not failures of the HTTP transport.
    const encoded = call.json === undefined ? undefined : JSON.stringify(call.json);
    const timeoutMs = call.timeoutMs === undefined ? this.timeoutMs : positiveTimeout(call.timeoutMs, "timeoutMs");
    const limit = call.maxBytes === undefined ? this.maxResponseBytes : byteLimit(call.maxBytes, "maxBytes");
    const headers: Record<string, string> = { ...this.headers, ...call.headers };
    if (encoded !== undefined) headers["Content-Type"] = "application/json";
    const { signal } = call;
    const controller = new AbortController();
    const abort = () => controller.abort(signal?.reason);
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) abort();
    const timer = setTimeout(() => controller.abort(new Error("Basal request timed out")), timeoutMs);
    let onAbort: () => void = () => {};
    const aborted = new Promise<never>((_, reject) => {
      onAbort = () => reject(new BasalTransportError("Basal HTTP request aborted", { cause: controller.signal.reason }));
      controller.signal.addEventListener("abort", onAbort, { once: true });
      if (controller.signal.aborted) onAbort();
    });
    const work = async (): Promise<object> => {
      let response: Response;
      let content: Uint8Array;
      let raw = "";
      try {
        const init: RequestInit & { duplex?: "half" } = {
          method: call.method, headers, signal: controller.signal, redirect: "error", credentials: "omit", cache: "no-store",
        };
        if (encoded !== undefined) init.body = encoded;
        else if (typeof call.body === "function") {
          // Streamed request bodies require half-duplex fetch (Node.js, Chromium over HTTP/2).
          init.body = call.body(controller.signal);
          init.duplex = "half";
        } else if (call.body !== undefined) init.body = call.body;
        response = await this.fetch(this.baseUrl + call.path, init);
        if (response.redirected || ([301, 302, 303, 307, 308].includes(response.status) && response.headers.has("Location"))) {
          await response.body?.cancel().catch(() => {});
          throw new BasalTransportError("Basal transport returned a redirect");
        }
        // A per-download cap limits successful artifact bytes. Error envelopes retain the client's normal cap
        // so a small artifact cap does not hide an actionable 404/429 and its Retry-After.
        content = await readBody(response, response.ok ? limit : this.maxResponseBytes, controller.signal);
        if (!call.bytes || !response.ok) raw = new TextDecoder("utf-8", { fatal: true }).decode(content);
      } catch (cause) {
        if (cause instanceof BasalError) throw cause;
        throw new BasalTransportError("Basal HTTP transport failed", { cause });
      }
      if (call.bytes && response.ok) return content;
      let data: unknown;
      try { data = JSON.parse(raw); }
      catch (cause) {
        if (response.ok) throw new BasalProtocolError("Basal returned invalid JSON", { cause });
        data = raw;
      }
      if (!response.ok) throw new BasalHTTPError(response.status, data, response.headers.get("Retry-After"));
      if (data === null || typeof data !== "object" || Array.isArray(data)) {
        throw new BasalProtocolError("Basal returned a JSON value other than an object");
      }
      return data;
    };
    try {
      if (controller.signal.aborted) return await aborted;
      return await Promise.race([work(), aborted]);
    } finally {
      controller.signal.removeEventListener("abort", onAbort);
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      // An answer can arrive before a streamed upload is fully sent (e.g. 413); stop its source.
      if (typeof call.body === "function") controller.abort(new Error("Basal request finished"));
    }
  }

  /** Raw response. For an alias, verify the cascade identity and automation flags before using any value. */
  decide(request: OnlineDecisionRequest, signal?: AbortSignal): Promise<DecisionResponse>;
  /** Typed reads support physical models and the Python router. Use decide(request) for native aliases. */
  decide<const Q extends QuestionSet, E extends ErrorMode = "request">(
    state: JsonValue, questions: Q, options?: DecisionOptions<E>,
  ): Promise<TypedDecisionResponse<Q, E>>;
  async decide(state: OnlineDecisionRequest | JsonValue, questionsOrSignal?: QuestionSet | AbortSignal, options: DecisionOptions = {}): Promise<DecisionResponse> {
    if (questionsOrSignal === undefined || ("aborted" in questionsOrSignal && typeof questionsOrSignal.addEventListener === "function")) {
      const request = state as OnlineDecisionRequest;
      const signal = questionsOrSignal as AbortSignal | undefined;
      if (request.files === undefined) return this.sendDecision(request, signal);
      const { files, ...body } = request;
      return this.sendDecision(body, signal, files);
    }
    const questions = {...questionsOrSignal as QuestionSet};
    const { files, ...fields } = options;
    const request = buildRequest(state as JsonValue, questions, fields);
    // Older servers can ignore the model. A physical model can also share the alias prefix.
    const possibleAlias = request.model?.startsWith("cascade-");
    if (possibleAlias) {
      const { models, cascades } = await this.models(fields.signal);
      const physical = Array.isArray(models) && models.some(model => model?.name === request.model);
      const absentFromAliases = cascades === undefined || (Array.isArray(cascades)
        && cascades.every(alias => typeof alias?.name === "string" && alias.name !== request.model));
      if (!physical || !absentFromAliases) {
        throw new TypeError("Typed calls require a physical model, use decide(request) for cascades");
      }
    }
    const response = await this.sendDecision(request, fields.signal, files);
    if (possibleAlias && response.model !== request.model) throw new BasalProtocolError("Unexpected physical model");
    const parsed = new Map<string, QuestionResult>();
    try {
      if (typeof response.model !== "string" || !response.model || !response.usage || Array.isArray(response.usage)
          || !Number.isSafeInteger(response.usage.input_tokens) || response.usage.input_tokens < 0
          || !Number.isSafeInteger(response.usage.output_tokens) || response.usage.output_tokens < 0
          || !response.answers || typeof response.answers !== "object" || Array.isArray(response.answers)) throw new TypeError("invalid decision envelope");
      for (const names of [response.usage.skipped, response.usage.errors]) {
        if (names !== undefined && !strings(names)) {
          throw new TypeError("invalid question names in usage");
        }
      }
      if (response.trace !== undefined) validateTrace(response.trace);
      if (requiresRawDecision(response)) throw new TypeError("Native or unknown cascade results require raw decision access");
      for (const [id, question] of Object.entries(questions)) {
        const raw = response.answers[id];
        const result = request.errors === "per_question" && isQuestionError(raw) ? raw : question.read(response, id);
        const trace = response.trace && Object.hasOwn(response.trace, id) ? response.trace[id] : undefined;
        parsed.set(id, result && trace ? { ...result, trace } : result);
      }
    }
    catch (cause) { throw new BasalProtocolError("Invalid typed Basal answer", {cause}); }
    const typed = {...response, answers: Object.fromEntries(parsed)};
    Object.defineProperty(typed, "raw", {value: response});
    Object.defineProperty(typed, "answer", {value: (key: string | number): QuestionResult => {
      if (typeof key !== "string" && typeof key !== "number") throw new TypeError("answer key must be a string or number");
      const answer = parsed.get(String(key));
      if (answer === undefined) throw new TypeError("answer key was not part of this response");
      return answer;
    }});
    return typed;
  }
  models(signal?: AbortSignal): Promise<ModelsResponse> {
    return this.call({ method: "GET", path: "v1/models", signal }) as Promise<ModelsResponse>;
  }
  async capabilities(model?: string, signal?: AbortSignal): Promise<Capabilities> {
    if (model !== undefined && (typeof model !== "string" || !model.trim())) throw new TypeError("invalid model");
    const path = model === undefined ? "v1/capabilities" : "v1/capabilities?model=" + encodeURIComponent(model);
    return this.call({ method: "GET", path, signal }) as Promise<Capabilities>;
  }

  /** Upload a JSONL input file (`purpose=batch`) from caller-owned bytes, a Blob or a stream; never fetches URLs. */
  async uploadFile(request: UploadFileRequest, options: TransferOptions = {}): Promise<FileObject> {
    const form = uploadForm(request);
    return await this.call({
      method: "POST", path: "v1/files", body: form.body, headers: { "Content-Type": form.contentType },
      signal: options.signal, timeoutMs: options.timeoutMs,
    }) as FileObject;
  }
  async listFiles(options: ListFilesOptions = {}): Promise<FileList> {
    return await this.call({ method: "GET", path: listPath("v1/files", options), signal: options.signal }) as FileList;
  }
  async getFile(fileId: string, options: RequestOptions = {}): Promise<FileObject> {
    return await this.call({ method: "GET", path: resourcePath("v1/files", fileId), signal: options.signal }) as FileObject;
  }
  async deleteFile(fileId: string, options: RequestOptions = {}): Promise<DeletedFile> {
    return await this.call({ method: "DELETE", path: resourcePath("v1/files", fileId), signal: options.signal }) as DeletedFile;
  }
  /** Raw file bytes (JSONL), buffered up to `maxBytes` (default `maxResponseBytes`); never JSON-parsed. */
  async downloadFile(fileId: string, options: DownloadOptions = {}): Promise<Uint8Array> {
    return await this.call({
      method: "GET", path: resourcePath("v1/files", fileId, "/content"), bytes: true,
      headers: { Accept: "application/jsonl, application/json" },
      signal: options.signal, timeoutMs: options.timeoutMs, maxBytes: options.maxBytes,
    });
  }
  async createBatch(request: CreateBatchRequest, options: CreateBatchOptions = {}): Promise<Batch> {
    const headers = idempotencyHeader(options.idempotencyKey);
    return await this.call({ method: "POST", path: "v1/batches", json: createBody(request), headers, signal: options.signal }) as Batch;
  }
  async listBatches(options: ListOptions = {}): Promise<BatchList> {
    const { after, limit } = options;
    const query = { ...(after === undefined ? {} : { after }), ...(limit === undefined ? {} : { limit }) };
    return await this.call({ method: "GET", path: listPath("v1/batches", query), signal: options.signal }) as BatchList;
  }
  async getBatch(batchId: string, options: RequestOptions = {}): Promise<Batch> {
    return await this.call({ method: "GET", path: resourcePath("v1/batches", batchId), signal: options.signal }) as Batch;
  }
  /** Request cancellation; the batch moves to `cancelling` and later `cancelled`. Does not wait. */
  async cancelBatch(batchId: string, options: RequestOptions = {}): Promise<Batch> {
    return await this.call({ method: "POST", path: resourcePath("v1/batches", batchId, "/cancel"), signal: options.signal }) as Batch;
  }
}
