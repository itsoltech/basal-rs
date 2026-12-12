import type {
  ActAnswer, Answer, AskIf, ChoiceAnswer, ConditionalOptions, DecisionRequest, DecisionResponse,
  ErrorMode, EvidenceSpan, JsonValue, MultiAnswer, MultiObjective, NoulAnswer, OnlineDecisionRequest, Question, QuestionError,
  ScoreAnswer, SelectionResult, ToolAnswer, ToolDefinition,
} from './index.js';
import { rankFields, validateRank, type RankAnswer, type RankCandidates, type RankOptions } from './rank.js';
import { requiresRawDecision } from './routing.js';

/** Required result metadata on the typed path; missing spans become an empty array. */
export type TypedChoiceAnswer<K extends string = string> = ChoiceAnswer<K> & {evidence: EvidenceSpan[]};
export type TypedNoulAnswer = NoulAnswer & {evidence: EvidenceSpan[]};
export type TypedScoreAnswer = ScoreAnswer & {evidence: EvidenceSpan[]};
export type TypedMultiAnswer<K extends string = string> = Omit<MultiAnswer<K>, 'evidence'>;
export type TypedActAnswer<K extends string = string, A extends string = string> = ActAnswer<K,A> & {evidence: EvidenceSpan[]};

export interface EvidenceOptions extends ConditionalOptions { evidence?: boolean }
interface PlainOptions extends EvidenceOptions { coverage?: number; max_error?: number }
export interface ChoiceOptions extends PlainOptions { option_keys?: 'show' | 'hide' }
export interface NoulOptions extends PlainOptions { decision_rule?: string; criteria?: Partial<Record<'true' | 'false', string>> }
export interface ScoreOptions extends PlainOptions { decision_rule?: string }
export interface MultiOptions<K extends string = string> extends ConditionalOptions {
  threshold?: number; min?: number; max?: number; objective?: MultiObjective;
  exclusive?: readonly K[]; fallback?: K; fallback_threshold?: number;
}
export interface ToolOptions extends MultiOptions {
  extra?: readonly ("answer_directly" | "ask_user" | "none")[];
  rank?: number; multi?: boolean; max_error?: number;
  /** Tool-description truncation cap; omitted keeps the server default (300), zero disables truncation. */
  description_chars?: number;
}
export interface ActOptions<K extends string = string, A extends string = string> extends EvidenceOptions {
  criteria?: Record<K, string>;
  defer_action?: A;
  max_error?: number;
}
export interface DecisionOptions<E extends ErrorMode = ErrorMode> extends Omit<OnlineDecisionRequest, 'state' | 'questions' | 'errors'> {
  errors?: E;
  signal?: AbortSignal;
}

// Preserve non-null inference for questions without ask_if, including concrete constructors.
type Gate = AskIf | undefined;
type Gated<O, G extends Gate> = O & { ask_if?: G };
type MaybeSkipped<A, G extends Gate> = A | (G extends undefined ? never : null);

function text(value: string, name: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${name} must be a nonempty string`);
  return value;
}
function criteria(values: Record<string, string>, min: number, max = Infinity): Record<string, string> {
  if (!values || typeof values !== 'object' || Array.isArray(values)) throw new TypeError('criteria must be an object');
  const entries = Object.entries(values);
  if (entries.length < min || entries.length > max) throw new TypeError('invalid number of criteria');
  for (const [key,value] of entries) { text(key,'criterion key'); text(value,'criterion description'); }
  return Object.fromEntries(entries);
}
function number(value: number, name: string, probability = false): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || (probability && (value < 0 || value > 1))) {
    throw new TypeError(`invalid ${name}`);
  }
  return value;
}
function evidence(options: EvidenceOptions): Question {
  if (options.evidence !== undefined && typeof options.evidence !== 'boolean') throw new TypeError('evidence must be boolean');
  return options.evidence ? {evidence:true} : {};
}

function conditions({ask_if, depends_on}: ConditionalOptions): ConditionalOptions {
  const fields: ConditionalOptions = {};
  if (depends_on !== undefined) {
    if (!Array.isArray(depends_on) || depends_on.some(id => typeof id !== 'string')) throw new TypeError('invalid depends_on');
    fields.depends_on = depends_on;
  }
  if (ask_if !== undefined) {
    if (!ask_if || typeof ask_if !== 'object' || Array.isArray(ask_if)) throw new TypeError('invalid ask_if');
    for (const values of Object.values(ask_if)) {
      if (!Array.isArray(values) || !values.length || values.some(v =>
          v !== null && typeof v !== 'string' && typeof v !== 'boolean' && !Number.isFinite(v))) {
        throw new TypeError('invalid ask_if answers');
      }
    }
    fields.ask_if = ask_if;
  }
  return fields;
}

function rate(value: number, name: string): number {
  if (!Number.isFinite(value) || value <= 0 || value >= 1) throw new TypeError(`invalid ${name}`);
  return value;
}

function plain(options: PlainOptions, decisionRule?: string): Question {
  const fields = evidence(options);
  for (const key of ['coverage', 'max_error'] as const) {
    const value = options[key];
    if (value !== undefined) fields[key] = rate(value, key);
  }
  if (decisionRule !== undefined) fields.decision_rule = text(decisionRule, 'decision_rule');
  return fields;
}

export function isQuestionError(value: unknown): value is QuestionError {
  if (!value || typeof value !== 'object' || Array.isArray(value) || 'type' in value) return false;
  return 'error' in value && typeof value.error === 'string' && 'code' in value && typeof value.code === 'string'
    && (!('decision_rules_code' in value) || typeof value.decision_rules_code === 'string');
}

function validatePlain(answer: ChoiceAnswer | NoulAnswer | ScoreAnswer, expectedKeys: string[]): void {
  if (answer.coverage !== undefined) rate(answer.coverage, 'coverage');
  if (answer.answer_set !== undefined && (!Array.isArray(answer.answer_set) || !answer.answer_set.length ||
      answer.answer_set.some(key => typeof key !== 'string' || !expectedKeys.includes(key)))) {
    throw new TypeError('invalid answer_set');
  }
  for (const key of ['max_error', 'coverage_note'] as const) {
    if (answer[key] !== undefined && typeof answer[key] !== 'string') throw new TypeError(`invalid ${key}`);
  }
  if (answer.abstain !== undefined && typeof answer.abstain !== 'boolean') throw new TypeError('invalid abstain');
  if (answer.type === 'choice' || answer.decision === undefined) return;
  const d = answer.decision;
  if (!d || d.experimental !== true || !expectedKeys.includes(d.key)
      || !Number.isSafeInteger(d.index) || d.index < 0 || d.index >= expectedKeys.length
      || !['threshold', 'argmax', 'round', 'baseline'].includes(d.method) || typeof d.rule_id !== 'string'
      || (d.rules_id !== null && typeof d.rules_id !== 'string')
      || (d.rules_sha256 !== null && typeof d.rules_sha256 !== 'string')
      || !['map', 'none'].includes(d.certification)) throw new TypeError('invalid decision');
  number(d.probability, 'decision probability', true);
}

/** Immutable snapshot of a typed question. Use factories or the concrete constructors. */
export abstract class QuestionSpec<A extends Answer = Answer, G extends Gate = Gate> {
  private readonly wire: Question;
  protected constructor(kind: A['type'], instructions: string, fields: Question, options: ConditionalOptions = {}) {
    this.wire = structuredClone({...fields, ...conditions(options), type:kind, instructions:text(instructions,'instructions')});
  }
  toJSON(): Question { return structuredClone(this.wire); }
  /** Validate and retrieve a physical model or Python router answer, or null if ask_if skipped it. */
  // NoInfer keeps the surrounding QuestionSet from widening an unconditional answer to include null.
  read(response: DecisionResponse, id: string): MaybeSkipped<A, NoInfer<G>> {
    const answer = response.answers?.[id];
    // A physical model with the same prefix can report abstain for max_error.
    if (requiresRawDecision(response, id) || (answer && Object.hasOwn(answer, 'abstain')
        && this.wire.max_error === undefined && response.model?.startsWith('cascade-'))) {
      throw new TypeError('Native or unknown cascade results require raw decision access');
    }
    if (answer === null && this.wire.ask_if !== undefined) return null as MaybeSkipped<A, G>;
    if (!answer || answer.type === undefined || answer.type !== this.wire.type) {
      throw new TypeError('Basal returned a missing or mismatched answer');
    }
    if (answer.review !== undefined && typeof answer.review !== 'boolean') throw new TypeError('invalid review');
    if (answer.type === 'rank') {
      validateRank(answer, this.wire.candidates, this.wire.limit);
      return {...answer} as A;
    }
    if (!answer.probabilities || typeof answer.probabilities !== 'object' || Array.isArray(answer.probabilities)) {
      throw new TypeError('invalid answer probabilities');
    }
    const fields: Record<string,Record<string,'number'|'string'|'object'|'boolean'>> = {
      choice:{confidence:'number'}, noul:{noul:'number',confidence:'number'},
      score:{score:'number',legend:'object',confidence:'number'},
      multi:{selected:'object',set_confidence:'number'},
      tool:answer.type==='tool'&&answer.multi ? {tools:'object',call:'boolean',set_confidence:'number'} : {call:'boolean',confidence:'number'},
      act:{expected_costs:'object',confidence:'number',calibration:'string'},
    };
    const data = answer as unknown as Record<string,unknown>;
    for (const [field,kind] of Object.entries(fields[answer.type]!)) {
      if (typeof data[field] !== kind || data[field] === null || (kind === 'number' && !Number.isFinite(data[field]))) {
        throw new TypeError('Basal returned an invalid answer field');
      }
    }
    for (const value of Object.values(answer.probabilities)) number(value,'probability',true);
    const expectedKeys = this.wire.type === 'noul' || (this.wire.type === 'act' && this.wire.criteria === undefined)
      ? ['true','false'] : Array.isArray(this.wire.criteria)
        ? this.wire.criteria.map((_,index)=>String(index)) : Object.keys(this.wire.criteria ?? {});
    if (expectedKeys.some(key=>!Object.hasOwn(answer.probabilities,key))) throw new TypeError('missing outcome probability');
    if (answer.evidence !== undefined) {
      if (!Array.isArray(answer.evidence)) throw new TypeError('invalid evidence');
      for (const span of answer.evidence) {
        if (!span || typeof span.text!=='string' || !Number.isSafeInteger(span.start) || !Number.isSafeInteger(span.end)
            || span.start<0 || span.end<0) throw new TypeError('invalid evidence span');
        number(span.probability,'evidence probability',true);
      }
    }

    if (answer.type === 'choice' && (typeof answer.choice !== 'string' || !Object.hasOwn(this.wire.criteria ?? {}, answer.choice))) {
      throw new TypeError('unknown choice');
    }
    if (answer.type === 'choice' || answer.type === 'noul' || answer.type === 'score') validatePlain(answer, expectedKeys);
    if (answer.type === 'multi' && (!Array.isArray(answer.selected) || answer.selected.some(k=>typeof k!=='string'||!Object.hasOwn(this.wire.criteria ?? {},k)))) throw new TypeError('invalid selected labels');
    if (answer.type === 'score' && (Array.isArray(answer.legend) || Object.values(answer.legend).some(v=>typeof v!=='string'))) throw new TypeError('invalid legend');
    if (answer.type === 'act') {
      const costs = this.wire.costs ?? {};
      const knownAction = (key: unknown) => typeof key === 'string' && Object.hasOwn(costs, key);
      if (!knownAction(answer.action) || (answer.refused !== undefined && !knownAction(answer.refused)) ||
          typeof answer.answer !== 'string' || !expectedKeys.includes(answer.answer) ||
          !['validated','unvalidated','text'].includes(answer.calibration)) throw new TypeError('invalid action');
      if (Array.isArray(answer.expected_costs) || Object.keys(costs).some(key=>!Object.hasOwn(answer.expected_costs,key))) throw new TypeError('invalid expected costs');
      for (const value of Object.values(answer.expected_costs)) number(value,'expected cost');
    }
    if (answer.type === 'multi' || (answer.type === 'tool' && answer.multi)) {
      validateSelection(answer, this.wire.objective ?? 'threshold');
    }
    if (answer.type === 'tool') {
      if ((answer.multi ?? false) !== (this.wire.multi ?? false)) throw new TypeError('mismatched tool mode');
      if (answer.multi) {
        if (!Array.isArray(answer.tools)||answer.tools.some(k=>typeof k!=='string'||!Object.hasOwn(answer.probabilities,k))) throw new TypeError('invalid selected tools');
      } else {
        if (answer.tool === null ? answer.deferred !== true : typeof answer.tool !== 'string'||!Object.hasOwn(answer.probabilities,answer.tool)) throw new TypeError('invalid selected tool');
        if (answer.deferred!==undefined&&typeof answer.deferred!=='boolean') throw new TypeError('invalid deferred');
        for(const key of ['refused','max_error'] as const) if(answer[key]!==undefined&&typeof answer[key]!=='string')throw new TypeError('invalid tool metadata');
      }
      if (answer.ranking!==undefined) {
        if(!Array.isArray(answer.ranking))throw new TypeError('invalid ranking');
        for(const entry of answer.ranking){if(!entry||typeof entry.tool!=='string'||!Object.hasOwn(answer.probabilities,entry.tool))throw new TypeError('invalid ranking entry');number(entry.probability,'ranking probability',true);}
      }
    }
    if(answer.type==='act'&&answer.deferred!==undefined&&typeof answer.deferred!=='boolean')throw new TypeError('invalid deferred');
    return {...answer,...(answer.type==='multi'||answer.type==='tool'?{}:{evidence:answer.evidence ?? []})} as A;
  }
}
export class ChoiceQuestion<K extends string = string, G extends Gate = undefined> extends QuestionSpec<TypedChoiceAnswer<K>, G> {
  constructor(instructions: string, values: Record<K,string>, options: Gated<ChoiceOptions, G> = {}) {
    if (options.option_keys !== undefined && !['show','hide'].includes(options.option_keys)) throw new TypeError('invalid option_keys');
    super('choice', instructions, {criteria: criteria(values,2,255), ...plain(options),
      ...(options.option_keys === 'hide' ? {option_keys:'hide'} : {})}, options);
  }
}
export class NoulQuestion<G extends Gate = undefined> extends QuestionSpec<TypedNoulAnswer, G> {
  constructor(instructions: string, options: Gated<NoulOptions, G> = {}) {
    const fields = plain(options, options.decision_rule);
    if (options.criteria !== undefined) fields.criteria = criteria(options.criteria, 0, 2);
    super('noul', instructions, fields, options);
  }
}
export class ScoreQuestion<G extends Gate = undefined> extends QuestionSpec<TypedScoreAnswer, G> {
  constructor(instructions: string, levels: readonly string[], options: Gated<ScoreOptions, G> = {}) {
    if (!Array.isArray(levels) || levels.length<2 || levels.length>255) throw new TypeError('score requires 2–255 ordered levels');
    super('score', instructions, {criteria:levels.map(v=>text(v,'level')), ...plain(options, options.decision_rule)}, options);
  }
}
export class RankQuestion extends QuestionSpec<RankAnswer, undefined> {
  constructor(instructions: string, candidates: RankCandidates, options: RankOptions = {}) {
    super('rank', instructions, rankFields(instructions, candidates, options));
  }
}
function selectionOptions(options: MultiOptions, keys?: readonly string[]): Question {
  const fields: Question={};
  const objective=options.objective ?? 'threshold';
  if(!['threshold','exact','iou','f1'].includes(objective))throw new TypeError('invalid objective');
  if(objective!=='threshold')fields.objective=objective;
  if(options.threshold!==undefined){if(objective!=='threshold')throw new TypeError('threshold applies only to objective threshold');fields.threshold=number(options.threshold,'threshold',true);}
  for(const key of ['min','max'] as const){const v=options[key];if(v!==undefined){if(!Number.isSafeInteger(v)||v<0)throw new TypeError(`invalid ${key}`);fields[key]=v;}}
  if(objective!=='threshold'&&options.min!==undefined&&options.max!==undefined&&options.min>options.max)throw new TypeError('min exceeds max');
  if(options.exclusive!==undefined){if(!Array.isArray(options.exclusive))throw new TypeError('exclusive must be an array');fields.exclusive=options.exclusive.map(k=>{text(k,'exclusive key');if(keys&&!keys.includes(k))throw new TypeError('unknown exclusive key');return k;});}
  if(options.fallback!==undefined){fields.fallback=text(options.fallback,'fallback');if(keys&&!keys.includes(options.fallback))throw new TypeError('unknown fallback');}
  if(keys && options.min!==undefined){
    const alone=new Set(options.exclusive);
    if(options.fallback!==undefined)alone.add(options.fallback);
    if(options.min>keys.length-alone.size)throw new TypeError('min exceeds labels selectable together');
  }
  if(options.fallback_threshold!==undefined){if(options.fallback===undefined)throw new TypeError('fallback_threshold requires fallback');fields.fallback_threshold=number(options.fallback_threshold,'fallback_threshold',true);}
  return fields;
}
function validateSelection(answer: SelectionResult, objective: MultiObjective): void {
  number(answer.set_confidence,'set_confidence',true);
  if(objective==='threshold')number(answer.threshold!,'threshold',true);
  else {
    if(answer.objective!==objective)throw new TypeError('mismatched objective');
    if(answer.expected_score!==null&&answer.expected_score!==undefined)number(answer.expected_score,'expected_score',true);
  }
}
export class MultiQuestion<K extends string = string, G extends Gate = undefined> extends QuestionSpec<TypedMultiAnswer<K>, G> {
  constructor(instructions: string, values: Record<K,string>, options: Gated<MultiOptions<K>, G> = {}) {
    if ('evidence' in options) throw new TypeError('multi does not support evidence');
    super('multi',instructions,{criteria:criteria(values,1),...selectionOptions(options,Object.keys(values))}, options);
  }
}
export class ToolQuestion<G extends Gate = undefined> extends QuestionSpec<ToolAnswer, G> {
  constructor(instructions: string, tools: readonly ToolDefinition[], options: Gated<ToolOptions, G> = {}) {
    if(!Array.isArray(tools)||tools.some(t=>!t||typeof t!=='object'||Array.isArray(t)))throw new TypeError('tools must contain definition objects');
    if(options.extra!==undefined&&(!Array.isArray(options.extra)||options.extra.some(k=>!['answer_directly','ask_user','none'].includes(k))))throw new TypeError('invalid extra tool option');
    if(options.multi!==undefined&&typeof options.multi!=='boolean')throw new TypeError('invalid multi');
    const fields: Question={tools,...(options.extra===undefined?{}:{extra:options.extra})};
    if(options.description_chars!==undefined){
      if(!Number.isSafeInteger(options.description_chars)||options.description_chars<0)
        throw new TypeError('description_chars must be a non-negative safe integer');
      fields.description_chars=options.description_chars;
    }
    if(options.rank!==undefined){if(!Number.isSafeInteger(options.rank)||options.rank<1)throw new TypeError('rank must be a positive integer');fields.rank=options.rank;}
    if(options.max_error!==undefined)fields.max_error=number(options.max_error,'max_error',true);
    const selection=selectionOptions(options);
    if(!options.multi&&Object.keys(selection).length)throw new TypeError('selection options require multi');
    if(options.multi){fields.multi=true;Object.assign(fields,selection);}
    super('tool',instructions,fields,options);
  }
}
export class ActQuestion<K extends string = 'true'|'false', A extends string = string, G extends Gate = undefined> extends QuestionSpec<TypedActAnswer<K,A>, G> {
  constructor(instructions: string, costs: Record<A,Record<NoInfer<K>,number>>, options: Gated<ActOptions<K,NoInfer<A>>, G> = {}) {
    const optionsMap=options.criteria===undefined?undefined:criteria(options.criteria,2,255);
    const outcomes=Object.keys(optionsMap ?? {'true':'Yes','false':'No'});
    if (!costs || typeof costs!=='object'||Array.isArray(costs)||!Object.keys(costs).length) throw new TypeError('act requires a cost matrix');
    const matrix: Record<string,Record<string,number>>={};
    for(const [action,row]of Object.entries(costs) as [string,Record<string,number>][]) {
      text(action,'action');
      if(!row||typeof row!=='object'||Array.isArray(row)||Object.keys(row).length!==outcomes.length||outcomes.some(k=>!Object.hasOwn(row,k)))throw new TypeError('each cost row must cover every outcome exactly');
      Object.defineProperty(matrix,action,{value:Object.fromEntries(Object.entries(row).map(([k,v])=>[k,number(v,'cost')])),enumerable:true});
    }
    if(options.defer_action!==undefined&&!Object.hasOwn(matrix,options.defer_action))throw new TypeError('unknown defer_action');
    super('act',instructions,{costs:matrix,...evidence(options),...(optionsMap?{criteria:optionsMap}:{}),
      ...(options.defer_action===undefined?{}:{defer_action:options.defer_action}),
      ...(options.max_error===undefined?{}:{max_error:number(options.max_error,'max_error',true)})}, options);
  }
}
export function choice<const K extends string, G extends Gate = undefined>(
  instructions: string, values: Record<K,string>, options?: Gated<ChoiceOptions, G>,
): ChoiceQuestion<K, G> { return new ChoiceQuestion(instructions, values, options); }
export function noul<G extends Gate = undefined>(instructions: string, options?: Gated<NoulOptions, G>): NoulQuestion<G> {
  return new NoulQuestion(instructions, options);
}
export function score<G extends Gate = undefined>(
  instructions: string, levels: readonly string[], options?: Gated<ScoreOptions, G>,
): ScoreQuestion<G> { return new ScoreQuestion(instructions, levels, options); }
export function multi<const K extends string, G extends Gate = undefined>(
  instructions: string, values: Record<K,string>, options?: Gated<MultiOptions<K>, G>,
): MultiQuestion<K, G> { return new MultiQuestion(instructions, values, options); }
export function act<const K extends string = 'true'|'false', const A extends string = string, G extends Gate = undefined>(
  instructions: string, costs: Record<A,Record<NoInfer<K>,number>>, options?: Gated<ActOptions<K,NoInfer<A>>, G>,
): ActQuestion<K,A,G> { return new ActQuestion<K,A,G>(instructions, costs, options); }
export function tool<G extends Gate = undefined>(
  instructions: string, tools: readonly ToolDefinition[], options?: Gated<ToolOptions, G>,
): ToolQuestion<G> { return new ToolQuestion(instructions, tools, options); }
export function rank(instructions: string, candidates: RankCandidates, options?: RankOptions): RankQuestion {
  return new RankQuestion(instructions, candidates, options);
}
export type QuestionSet = Record<string, QuestionSpec>;
type AnswerFor<Q extends QuestionSpec, E extends ErrorMode> = ReturnType<Q['read']> | ('per_question' extends E ? QuestionError : never);
export type TypedDecisionResponse<Q extends QuestionSet, E extends ErrorMode = 'request'> = Omit<DecisionResponse,'answers'> & {
  answers: { [K in keyof Q]: AnswerFor<Q[K], E> };
  answer<K extends keyof Q & (string | number)>(key: K): AnswerFor<Q[K], E>;
  raw: DecisionResponse;
};
export function buildRequest(state: JsonValue, questions: QuestionSet, options: Omit<DecisionOptions, 'files'>): DecisionRequest {
  if ('files' in options && options.files !== undefined) throw new TypeError('use decide for multipart files');
  if(state===null||state===undefined)throw new TypeError('state must not be null/undefined');
  if(!questions||!Object.keys(questions).length)throw new TypeError('questions must not be empty');
  if(Object.getOwnPropertySymbols(questions).length)throw new TypeError('question keys must be strings or numbers');
  const entries=Object.entries(questions).map(([id,q])=>{text(id,'question ID');if(!(q instanceof QuestionSpec))throw new TypeError('expected typed question');return [id,q.toJSON()] as const;});
  if(options.model!==undefined)text(options.model,'model');
  if(options.errors!==undefined&&!['request','per_question'].includes(options.errors))throw new TypeError('invalid errors');
  if(options.trace!==undefined&&typeof options.trace!=='boolean')throw new TypeError('invalid trace');
  if(options.think!==undefined&&!['off','auto','force'].includes(options.think))throw new TypeError('invalid think');
  if(options.think_text!==undefined&&typeof options.think_text!=='boolean')throw new TypeError('invalid think_text');
  if(options.early_exit!==undefined&&options.early_exit!==null&&typeof options.early_exit!=='string')throw new TypeError('invalid early_exit');
  if(options.lang!==undefined&&!['pl','en'].includes(options.lang))throw new TypeError('invalid lang');
  if(options.detail!==undefined&&!['default','high'].includes(options.detail))throw new TypeError('invalid detail');
  if(options.media!==undefined&&(!Array.isArray(options.media)||options.media.length<1||options.media.length>8||options.media.some(m=>!m||!['image','audio'].includes(m.type)||typeof m.data!=='string'||!m.data.trim())))throw new TypeError('invalid media');
  const request: DecisionRequest = {state, questions:Object.fromEntries(entries)};
  if (options.lang !== undefined) request.lang = options.lang;
  if (options.detail !== undefined) request.detail = options.detail;
  if (options.media !== undefined) request.media = structuredClone(options.media);
  if (options.model !== undefined) request.model = options.model;
  if (options.errors !== undefined) request.errors = options.errors;
  if (options.trace !== undefined) request.trace = options.trace;
  if (options.think !== undefined) request.think = options.think;
  if (options.think_text !== undefined) request.think_text = options.think_text;
  if (options.early_exit != null) request.early_exit = options.early_exit;
  return request;
}
