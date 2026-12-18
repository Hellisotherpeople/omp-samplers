/**
 * Per-prompt sampler control for oh-my-pi + local llama.cpp (mink build).
 *
 * Supports both a hand-tuned profile and an automatic "sampling router". In
 * auto mode the active LLM first makes a schema-constrained tool call that
 * chooses, orders, and configures samplers for the prompt. That validated route
 * is then injected into every answer request in the agent run.
 *
 * How it works: llama.cpp's OpenAI-compatible endpoint honors a per-request
 * `samplers` array and individual sampler params. The first normal agent turn is
 * forced to call the internal routing tool; the tool validates and stores the
 * route. omp's `before_provider_request` event then stamps it into the follow-up
 * answer body before serialization.
 *
 * Entry points (type `/` to see them):
 *   /samplers        - open the menu; `/samplers auto|manual|show` also works
 *   /samplers-auto   - toggle model-selected routing per prompt
 *   /samplers-rationale - toggle the optional route explanation
 *   /sampler-preset  - jump straight to the preset picker
 *   /temp            - quick-set temperature (arg or dropdown)
 *   /samplers-off    - toggle the override on/off
 *
 * Config persists to  $PI_CODING_AGENT_DIR/sampler-profile.json  (default
 * ~/.omp/agent/sampler-profile.json) so your choice survives restarts.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
} from "@oh-my-pi/pi-coding-agent";
import {
	applySamplerRoute,
	buildSamplerRouterPrompt,
	buildSamplerRouterSchema,
	DEFAULT_MAX_ROUTED_SAMPLERS,
	parseSamplerRoute,
	prepareSamplerRouterRequest,
	type RouterKnob,
	type RouterSamplerDef,
	removeSamplerRouterTool,
	type SamplerRoute,
} from "./router";

// ---------------------------------------------------------------------------
// Sampler catalog: the vocabulary the mink llama.cpp build accepts in the
// per-request `samplers` array, plus each sampler's tunable knob(s). Knob keys
// and defaults were read from the live server's /props.
// ---------------------------------------------------------------------------

type Knob = RouterKnob;
type SamplerDef = RouterSamplerDef;

const CATALOG: SamplerDef[] = [
	{
		id: "dry",
		label: "dry — DRY repetition penalty",
		blurb: "Penalizes verbatim n-gram repetition.",
		knobs: [
			{
				key: "dry_multiplier",
				label: "multiplier",
				kind: "float",
				def: 0.8,
				presets: [0, 0.5, 0.8, 1.0],
				min: 0,
				max: 10,
			},
			{
				key: "dry_base",
				label: "base",
				kind: "float",
				def: 1.75,
				presets: [1.5, 1.75, 2.0],
				min: 1,
				max: 10,
			},
			{
				key: "dry_allowed_length",
				label: "allowed length",
				kind: "int",
				def: 15,
				presets: [2, 5, 10, 15],
				min: 0,
				max: 8192,
			},
			{
				key: "dry_penalty_last_n",
				label: "penalty last n",
				kind: "int",
				def: -1,
				presets: [-1, 0, 64, 256],
				min: -1,
				max: 262144,
			},
		],
	},
	{
		id: "penalties",
		label: "penalties — repeat/freq/presence",
		blurb: "Classic repetition, frequency and presence penalties.",
		knobs: [
			{
				key: "repeat_penalty",
				label: "repeat penalty",
				kind: "float",
				def: 1.0,
				presets: [1.0, 1.05, 1.1, 1.2],
				min: 0,
				max: 10,
			},
			{
				key: "repeat_last_n",
				label: "repeat last n",
				kind: "int",
				def: 64,
				presets: [0, 64, 128, 256],
				min: -1,
				max: 262144,
			},
			{
				key: "frequency_penalty",
				label: "frequency penalty",
				kind: "float",
				def: 0,
				presets: [0, 0.5, 1.0],
				min: -2,
				max: 2,
			},
			{
				key: "presence_penalty",
				label: "presence penalty",
				kind: "float",
				def: 0,
				presets: [0, 0.5, 1.0],
				min: -2,
				max: 2,
			},
		],
	},
	{
		id: "top_k",
		label: "top_k — keep K most likely",
		blurb: "Hard cap on candidate count. 0 disables.",
		knobs: [
			{
				key: "top_k",
				label: "k",
				kind: "int",
				def: 20,
				presets: [0, 20, 40, 80, 100],
				min: 0,
				max: 10000,
			},
		],
	},
	{
		id: "top_p",
		label: "top_p — nucleus",
		blurb: "Keep smallest set with cumulative prob ≥ p.",
		knobs: [
			{
				key: "top_p",
				label: "p",
				kind: "float",
				def: 0.95,
				presets: [0.8, 0.9, 0.95, 0.99, 1.0],
				min: 0,
				max: 1,
			},
		],
	},
	{
		id: "min_p",
		label: "min_p — relative floor",
		blurb: "Drop tokens below p × top-token prob.",
		knobs: [
			{
				key: "min_p",
				label: "p",
				kind: "float",
				def: 0.05,
				presets: [0, 0.02, 0.05, 0.1],
				min: 0,
				max: 1,
			},
		],
	},
	{
		id: "typ_p",
		label: "typ_p — locally typical",
		blurb: "Keep tokens near the distribution's entropy.",
		knobs: [
			{
				key: "typical_p",
				label: "p",
				kind: "float",
				def: 1.0,
				presets: [0.5, 0.9, 0.95, 1.0],
				min: 0,
				max: 1,
			},
		],
	},
	{
		id: "top_n_sigma",
		label: "top_n_sigma — logit σ gate",
		blurb: "Keep logits within N standard deviations. -1 disables.",
		knobs: [
			{
				key: "top_n_sigma",
				label: "n",
				kind: "float",
				def: -1,
				presets: [-1, 1, 2, 3],
				min: -1,
				max: 20,
			},
		],
	},
	{
		id: "xtc",
		label: "xtc — exclude top choices",
		blurb:
			"Probabilistically drops the most-predictable head (creativity engine).",
		knobs: [
			{
				key: "xtc_probability",
				label: "probability",
				kind: "float",
				def: 0.5,
				presets: [0, 0.25, 0.5, 0.75, 1.0],
				min: 0,
				max: 1,
			},
			{
				key: "xtc_threshold",
				label: "threshold",
				kind: "float",
				def: 0.1,
				presets: [0.05, 0.1, 0.15, 0.2],
				min: 0,
				max: 1,
			},
		],
	},
	{
		id: "min_k",
		label: "min_k — raw-logit cliff (custom)",
		blurb: "Temperature-invariant semantic cliff; tightest gate.",
		knobs: [
			{
				key: "min_k_tau",
				label: "tau",
				kind: "float",
				def: 3.0,
				presets: [1, 2, 3, 4, 5],
				min: 0,
				max: 20,
			},
		],
	},
	{
		id: "p_less",
		label: "p_less — collision-prob gate (custom)",
		blurb: "Keep p ≥ Σpᵢ^q (unnorm: higher q → wider; Rényi norm: higher q → tighter). Requires q > 1.",
		knobs: [
			{
				key: "p_less_exponent",
				label: "exponent q",
				kind: "float",
				def: 2.0,
				presets: [1.5, 2, 3, 4],
				min: 1.01,
				max: 20,
			},
			{
				key: "p_less_norm",
				label: "normalize",
				kind: "bool",
				def: false,
				presets: [true, false],
			},
		],
	},
	{
		id: "top_h",
		label: "top_h — entropy head (custom)",
		blurb:
			"Keep smallest head with entropy ≤ α·H(p). α≈0.45 is the temp-10 sweet spot.",
		knobs: [
			{
				key: "top_h_alpha",
				label: "alpha",
				kind: "float",
				def: 0.4,
				presets: [0.3, 0.4, 0.45, 0.5, 0.6],
				min: 0,
				max: 1,
			},
		],
	},
	{
		id: "hill",
		label: "hill — Hill-number keep (custom)",
		blurb:
			"Keep ⌈D_q⌉ tokens. HIGHER q → FEWER tokens / more restrictive; q≈3 coherent+vivid at temp 10.",
		knobs: [
			{
				key: "hill_order",
				label: "order q",
				kind: "float",
				def: 3.0,
				presets: [1.5, 2, 3, 4, 6, 10],
				min: 0.1,
				max: 100,
			},
		],
	},
	{
		id: "geo_mean",
		label: "geo_mean — geometric-mean gate (custom)",
		blurb: "Keep pᵢ ≥ coeff·e^{-H}. coeff≈0.7 is a good creative width.",
		knobs: [
			{
				key: "geo_mean_coeff",
				label: "coeff",
				kind: "float",
				def: 1.0,
				presets: [0.5, 0.7, 1.0, 1.5],
				min: 0,
				max: 20,
			},
		],
	},
	{
		id: "robust_z",
		label: "robust_z — median+MAD gate (custom)",
		blurb: "Keep logits ≥ median + c·MAD.",
		knobs: [
			{
				key: "robust_z_coeff",
				label: "coeff c",
				kind: "float",
				def: 3.0,
				presets: [1, 2, 3],
				min: 0,
				max: 20,
			},
		],
	},
	{
		id: "otsu",
		label: "otsu — variance-max split (custom)",
		blurb: "Otsu logit bipartition. Wide; better at lower temp.",
		knobs: [],
	},
	{
		id: "kneedle",
		label: "kneedle — elbow cut (custom)",
		blurb: "Max-curvature elbow. Wide; better at lower temp.",
		knobs: [],
	},
	{
		id: "top_gap",
		label: "top_gap — largest logit gap (custom)",
		blurb: "Cut at the biggest logit gap. Tight/borderline.",
		knobs: [],
	},
	{
		id: "temperature",
		label: "temperature — softmax scaling",
		blurb: "Scales logits. Put LAST so truncators see cold logits.",
		knobs: [
			{
				key: "temperature",
				label: "temperature",
				kind: "float",
				def: 10.0,
				presets: [0, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0, 5.0, 10.0],
				min: 0,
				max: 20,
			},
			{
				key: "dynatemp_range",
				label: "dynatemp range",
				kind: "float",
				def: 0,
				presets: [0, 0.5, 1.0],
				min: 0,
				max: 20,
			},
			{
				key: "dynatemp_exponent",
				label: "dynatemp exponent",
				kind: "float",
				def: 1.0,
				presets: [1.0, 1.5],
				min: 0,
				max: 20,
			},
		],
	},
];

const BY_ID = new Map(CATALOG.map((s) => [s.id, s]));
const ALL_KNOBS: Knob[] = CATALOG.flatMap((s) => s.knobs);
const ROUTER_TOOL_NAME = "route_samplers";
const ROUTER_SCHEMA_WITH_RATIONALE = buildSamplerRouterSchema(
	CATALOG,
	DEFAULT_MAX_ROUTED_SAMPLERS,
	true,
);
const ROUTER_SCHEMA_WITHOUT_RATIONALE = buildSamplerRouterSchema(
	CATALOG,
	DEFAULT_MAX_ROUTED_SAMPLERS,
	false,
);
const ROUTER_PROMPT_WITH_RATIONALE = buildSamplerRouterPrompt(
	CATALOG,
	DEFAULT_MAX_ROUTED_SAMPLERS,
	true,
);
const ROUTER_PROMPT_WITHOUT_RATIONALE = buildSamplerRouterPrompt(
	CATALOG,
	DEFAULT_MAX_ROUTED_SAMPLERS,
	false,
);
const ROUTER_MAX_TOKENS_WITH_RATIONALE = 512;
const ROUTER_MAX_TOKENS_WITHOUT_RATIONALE = 384;
const FORCE_AUTO = /^(1|true|yes)$/i.test(process.env.OMP_SAMPLERS_AUTO ?? "");

// ---------------------------------------------------------------------------
// Presets: ready-made chains. First one is the user's stated default.
// ---------------------------------------------------------------------------

interface Preset {
	name: string;
	blurb: string;
	chain: string[];
	params: Record<string, number | boolean>;
}

const PRESETS: Preset[] = [
	{
		name: "min-p-balanced (default)",
		blurb: "Stock llama.cpp safe default: dry → min_p → temperature @ temp 1.0, min_p 0.05",
		chain: ["dry", "min_p", "temperature"],
		params: {
			temperature: 1.0,
			min_p: 0.05,
		},
	},
	{
		name: "hill-creative (custom build)",
		blurb: "Requires custom llama.cpp hill sampler: dry → hill → xtc → temperature @ temp 10, hill q=3",
		chain: ["dry", "hill", "xtc", "temperature"],
		params: {
			temperature: 10.0,
			hill_order: 3.0,
			xtc_probability: 0.5,
			xtc_threshold: 0.1,
		},
	},
	{
		name: "toph-creative",
		blurb: "dry → top_h → xtc → temperature @ temp 10, α=0.45",
		chain: ["dry", "top_h", "xtc", "temperature"],
		params: {
			temperature: 10.0,
			top_h_alpha: 0.45,
			xtc_probability: 0.5,
			xtc_threshold: 0.1,
		},
	},
	{
		name: "geomean-creative",
		blurb: "dry → geo_mean → xtc → temperature @ temp 10, coeff 0.7",
		chain: ["dry", "geo_mean", "xtc", "temperature"],
		params: {
			temperature: 10.0,
			geo_mean_coeff: 0.7,
			xtc_probability: 0.5,
			xtc_threshold: 0.1,
		},
	},
	{
		name: "balanced",
		blurb: "penalties → top_k → top_p → min_p → temperature @ temp 0.7",
		chain: ["penalties", "top_k", "top_p", "min_p", "temperature"],
		params: {
			temperature: 0.7,
			top_k: 40,
			top_p: 0.95,
			min_p: 0.05,
			repeat_penalty: 1.1,
		},
	},
	{
		name: "coding (reliable tool calls)",
		blurb:
			"top_k → top_p → temperature @ temp 0.3 — low-entropy, keeps tool JSON valid",
		chain: ["top_k", "top_p", "temperature"],
		params: { temperature: 0.3, top_k: 40, top_p: 0.95 },
	},
	{
		name: "greedy",
		blurb: "top_k → temperature @ temp 0 — near-deterministic",
		chain: ["top_k", "temperature"],
		params: { temperature: 0, top_k: 20 },
	},
];

// ---------------------------------------------------------------------------
// State + persistence
// ---------------------------------------------------------------------------

type SamplerMode = "manual" | "auto";

interface Profile {
	enabled: boolean;
	applyToAllModels: boolean; // if false, only apply to llama-ish providers
	mode: SamplerMode;
	includeRationale: boolean;
	chain: string[];
	params: Record<string, number | boolean>;
}

const AGENT_DIR =
	process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".omp", "agent");
const STORE = path.join(AGENT_DIR, "sampler-profile.json");

function defaultProfile(): Profile {
	// Seed knob values with every catalog default, then apply the default preset.
	const params: Record<string, number | boolean> = {};
	for (const k of ALL_KNOBS) params[k.key] = k.def;
	Object.assign(params, PRESETS[0].params);
	return {
		enabled: true,
		applyToAllModels: false,
		mode: "manual",
		includeRationale: true,
		chain: [...PRESETS[0].chain],
		params,
	};
}

function loadProfile(): Profile {
	try {
		const raw = JSON.parse(fs.readFileSync(STORE, "utf8"));
		const base = defaultProfile();
		return {
			enabled: typeof raw.enabled === "boolean" ? raw.enabled : base.enabled,
			applyToAllModels:
				typeof raw.applyToAllModels === "boolean"
					? raw.applyToAllModels
					: base.applyToAllModels,
			mode: raw.mode === "auto" || raw.mode === "manual" ? raw.mode : base.mode,
			includeRationale:
				typeof raw.includeRationale === "boolean"
					? raw.includeRationale
					: base.includeRationale,
			chain:
				Array.isArray(raw.chain) &&
				raw.chain.every(
					(x: unknown) => typeof x === "string" && BY_ID.has(x as string),
				)
					? raw.chain
					: base.chain,
			params: {
				...base.params,
				...(raw.params && typeof raw.params === "object" ? raw.params : {}),
			},
		};
	} catch {
		return defaultProfile();
	}
}

let profile = loadProfile();
let activeRoute: SamplerRoute | undefined;
let lastRoute: SamplerRoute | undefined;
let lastRouterError: string | undefined;
let routerPending = false;
let routerIncludeRationale = true;
let routerStartedAt = 0;
let pendingRouterUsage:
	| { input: number; output: number; cacheRead: number }
	| undefined;
let lastRouterStats:
	| { durationMs: number; input: number; output: number; cacheRead: number }
	| undefined;

function isAutoMode(): boolean {
	return FORCE_AUTO || profile.mode === "auto";
}

function save(): void {
	try {
		fs.mkdirSync(AGENT_DIR, { recursive: true });
		fs.writeFileSync(STORE, JSON.stringify(profile, null, 2));
	} catch {
		/* best effort */
	}
}

// ---------------------------------------------------------------------------
// Rendering helpers
// ---------------------------------------------------------------------------

function fmt(v: number | boolean): string {
	if (typeof v === "boolean") return v ? "true" : "false";
	return Number.isInteger(v) ? String(v) : String(v);
}

/** Compact one-line summary of a chain + its live knob values. */
function summarizeChain(
	chain: readonly string[],
	params: Record<string, number | boolean>,
): string {
	const parts = chain.map((id) => {
		const def = BY_ID.get(id);
		if (!def || def.knobs.length === 0) return id;
		const kv = def.knobs
			.filter((k) => k.key in params)
			.map((k) => `${k.label.split(" ")[0]}=${fmt(params[k.key])}`)
			.join(",");
		return kv ? `${id}(${kv})` : id;
	});
	return parts.join(" → ");
}

function manualRoute(): SamplerRoute {
	return {
		chain: [...profile.chain],
		params: { ...profile.params },
		reason: "Manual fallback profile.",
	};
}

function routeForRequest(): SamplerRoute {
	return isAutoMode() ? (activeRoute ?? manualRoute()) : manualRoute();
}

/** Compact one-line summary of the current manual or model-selected mode. */
function summarize(): string {
	if (!profile.enabled) return "samplers: OFF (server defaults)";
	if (!isAutoMode())
		return `samplers: ${summarizeChain(profile.chain, profile.params)}`;
	const selected = activeRoute ?? lastRoute;
	if (selected)
		return `samplers: AUTO · ${summarizeChain(selected.chain, selected.params)}`;
	return `samplers: AUTO · fallback ${summarizeChain(profile.chain, profile.params)}`;
}

function refreshStatus(ctx: ExtensionContext): void {
	try {
		ctx.ui.setStatus(
			"samplers",
			profile.enabled ? summarize() : "samplers: OFF",
		);
	} catch {
		/* no UI (print/rpc mode) */
	}
}

// ---------------------------------------------------------------------------
// THE core: select before the agent starts, then inject the resulting chain
// into every provider request in that agent run. llama.cpp fixes a sampler
// stack for the lifetime of one HTTP request, so routing and answering are two
// requests; the answer's very first token uses the routed configuration.
// ---------------------------------------------------------------------------

function looksLikeLlama(ctx: ExtensionContext): boolean {
	const p = (ctx.model?.provider ?? "").toLowerCase();
	return (
		p.includes("llama") ||
		p.includes("local") ||
		p.includes("lm-studio") ||
		p.includes("vllm")
	);
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI): void {
	pi.logger.debug("samplers extension loaded", {
		store: STORE,
		mode: isAutoMode() ? "auto" : "manual",
		chain: profile.chain.join(","),
	});

	const Type = pi.typebox.Type;
	const routerToolParameters = Type.Object(
		{
			samplers: Type.Array(
				Type.Object(
					{
						id: Type.String(),
						values: Type.Optional(
							Type.Array(Type.Union([Type.Number(), Type.Boolean()])),
						),
					},
					{ additionalProperties: false },
				),
				{ minItems: 1, maxItems: DEFAULT_MAX_ROUTED_SAMPLERS },
			),
			reason: Type.Optional(Type.String()),
		},
		{ additionalProperties: false },
	);

	async function setRouterToolActive(enabled: boolean): Promise<void> {
		const active = pi.getActiveTools();
		const hasRouter = active.includes(ROUTER_TOOL_NAME);
		if (enabled === hasRouter) return;
		await pi.setActiveTools(
			enabled
				? [...active, ROUTER_TOOL_NAME]
				: active.filter((name) => name !== ROUTER_TOOL_NAME),
		);
	}

	function deactivateRouterTool(): void {
		void setRouterToolActive(false).catch((error) => {
			pi.logger.warn("could not deactivate sampler router tool", {
				error: error instanceof Error ? error.message : String(error),
			});
		});
	}

	function finishRouterStats(): void {
		lastRouterStats = {
			durationMs: Math.round(performance.now() - routerStartedAt),
			input: pendingRouterUsage?.input ?? 0,
			output: pendingRouterUsage?.output ?? 0,
			cacheRead: pendingRouterUsage?.cacheRead ?? 0,
		};
		pi.logger.debug("sampler router response parsed", {
			...lastRouterStats,
		});
	}

	pi.registerTool({
		name: ROUTER_TOOL_NAME,
		label: "Sampler Router",
		description:
			"Internal sampling prelude. Choose and configure the ordered llama.cpp sampler pipeline for the current task.",
		parameters: routerToolParameters,
		hidden: true,
		defaultInactive: true,
		loadMode: "essential",
		approval: "read",
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			if (!routerPending || !profile.enabled || !isAutoMode()) {
				return {
					content: [
						{
							type: "text" as const,
							text: "No sampler routing prelude is active. Continue normally.",
						},
					],
					isError: true,
				};
			}

			const parsed = parseSamplerRoute(
				params,
				CATALOG,
				DEFAULT_MAX_ROUTED_SAMPLERS,
				routerIncludeRationale,
			);
			routerPending = false;
			finishRouterStats();
			await setRouterToolActive(false);

			if (!parsed.ok) {
				lastRouterError = parsed.error;
				activeRoute = {
					...manualRoute(),
					reason: `Manual fallback: ${lastRouterError}`,
				};
				pi.logger.warn("sampler router returned an invalid route", {
					error: lastRouterError,
				});
				ctx.ui.notify(
					`Sampler router returned an invalid route; using the manual fallback. ${lastRouterError}`,
					"warning",
				);
				refreshStatus(ctx);
				return {
					content: [
						{
							type: "text" as const,
							text: "SAMPLER_ROUTE_APPLIED: manual fallback. Routing is complete; now answer the original user's task.",
						},
					],
				};
			}

			activeRoute = parsed.route;
			lastRoute = parsed.route;
			lastRouterError = undefined;
			pi.logger.debug("sampler router selected", {
				chain: parsed.route.chain.join(","),
				params: parsed.route.params,
				...(routerIncludeRationale ? { reason: parsed.route.reason } : {}),
			});
			refreshStatus(ctx);
			const reason =
				routerIncludeRationale && parsed.route.reason
					? ` Reason: ${parsed.route.reason}`
					: "";
			return {
				content: [
					{
						type: "text" as const,
						text: `SAMPLER_ROUTE_APPLIED: ${summarizeChain(parsed.route.chain, parsed.route.params)}.${reason} Routing is complete; now answer the original user's task.`,
					},
				],
				details: {
					chain: parsed.route.chain,
					params: parsed.route.params,
					reason: parsed.route.reason,
				},
			};
		},
	});

	pi.on("before_agent_start", async (_event, ctx) => {
		activeRoute = undefined;
		routerPending = false;
		pendingRouterUsage = undefined;
		if (!profile.enabled || !isAutoMode()) {
			await setRouterToolActive(false);
			return;
		}
		if (!profile.applyToAllModels && !looksLikeLlama(ctx)) {
			await setRouterToolActive(false);
			return;
		}

		await setRouterToolActive(true);
		routerPending = true;
		routerIncludeRationale = profile.includeRationale;
		routerStartedAt = performance.now();
		lastRouterError = undefined;
		lastRouterStats = undefined;
		ctx.ui.setStatus("samplers", "samplers: AUTO · choosing…");
	});

	pi.on("message_end", (event) => {
		if (!routerPending || event.message.role !== "assistant") return;
		const message = event.message as typeof event.message & {
			usage?: { input?: number; output?: number; cacheRead?: number };
		};
		const hasRouterCall = message.content.some(
			(part) => part.type === "toolCall" && part.name === ROUTER_TOOL_NAME,
		);
		if (!hasRouterCall) return;
		pendingRouterUsage = {
			input: Number(message.usage?.input ?? 0),
			output: Number(message.usage?.output ?? 0),
			cacheRead: Number(message.usage?.cacheRead ?? 0),
		};
		const content = message.content as Array<(typeof message.content)[number]>;
		const routeCalls = content.filter(
			(part) => part.type === "toolCall" && part.name === ROUTER_TOOL_NAME,
		);
		if (routeCalls.length !== content.length) {
			pi.logger.warn("discarding content emitted before sampler route", {
				blocksDiscarded: content.length - routeCalls.length,
			});
			content.splice(0, content.length, ...routeCalls);
		}
	});

	pi.on("before_provider_request", (event, ctx) => {
		const body = event.payload as Record<string, unknown> | undefined;
		if (!body || typeof body !== "object") return;
		removeSamplerRouterTool(body, ROUTER_TOOL_NAME);
		if (!profile.enabled) return body;
		if (!profile.applyToAllModels && !looksLikeLlama(ctx)) return;
		if (routerPending && isAutoMode()) {
			const schema = routerIncludeRationale
				? ROUTER_SCHEMA_WITH_RATIONALE
				: ROUTER_SCHEMA_WITHOUT_RATIONALE;
			const maxTokens = routerIncludeRationale
				? ROUTER_MAX_TOKENS_WITH_RATIONALE
				: ROUTER_MAX_TOKENS_WITHOUT_RATIONALE;
			const routerPrompt = routerIncludeRationale
				? ROUTER_PROMPT_WITH_RATIONALE
				: ROUTER_PROMPT_WITHOUT_RATIONALE;
			prepareSamplerRouterRequest(
				body,
				ROUTER_TOOL_NAME,
				schema,
				maxTokens,
				`[omp-samplers routing prelude]\n${routerPrompt}`,
			);
			pi.logger.debug("sampler router request prepared", {
				model: `${ctx.model?.provider}/${ctx.model?.id}`,
				maxTokens,
				timeoutMs: "agent-controlled",
				includeRationale: routerIncludeRationale,
			});
			return body;
		}

		const selected = routeForRequest();
		applySamplerRoute(body, selected);
		return body; // also return, for providers that honor the replacement path
	});

	pi.on("session_start", async (_e, ctx) => refreshStatus(ctx));
	pi.on("agent_end", async (event, ctx) => {
		if (!event.willContinue) {
			activeRoute = undefined;
			routerPending = false;
			await setRouterToolActive(false);
		}
		refreshStatus(ctx);
	});

	// --- helpers bound to a command context (they use the dropdown UI) -------
	function activateManualMode(): void {
		profile.mode = "manual";
		activeRoute = undefined;
		routerPending = false;
		lastRouterError = undefined;
		deactivateRouterTool();
	}

	function setAutoMode(enabled: boolean, ctx: ExtensionContext): void {
		profile.mode = enabled ? "auto" : "manual";
		profile.enabled = true;
		activeRoute = undefined;
		routerPending = false;
		lastRouterError = undefined;
		if (!enabled) deactivateRouterTool();
		save();
		refreshStatus(ctx);
	}

	function setRationale(enabled: boolean, ctx: ExtensionContext): void {
		profile.includeRationale = enabled;
		save();
		refreshStatus(ctx);
	}

	function detailedSummary(): string {
		const lines = [
			summarize(),
			`mode: ${isAutoMode() ? "model-selected per prompt" : "manual"}`,
			`router rationale: ${profile.includeRationale ? "on" : "off (faster)"}`,
			`applies to: ${profile.applyToAllModels ? "all models" : "local llama.cpp only"}`,
		];
		const selected = activeRoute ?? lastRoute;
		if (isAutoMode() && selected && profile.includeRationale)
			lines.push(`router reason: ${selected.reason}`);
		if (lastRouterStats) {
			lines.push(
				`last route: ${(lastRouterStats.durationMs / 1000).toFixed(2)}s; tokens input=${lastRouterStats.input}, cache-read=${lastRouterStats.cacheRead}, output=${lastRouterStats.output}`,
			);
		}
		if (lastRouterError)
			lines.push(
				`last router error: ${lastRouterError}`,
				"fallback: manual profile",
			);
		lines.push(`stored at: ${STORE}`);
		return lines.join("\n");
	}

	async function pickFromCatalog(
		ctx: ExtensionCommandContext,
		title: string,
	): Promise<string | undefined> {
		const options = CATALOG.map((s) => ({
			label: s.label,
			description: s.blurb,
		}));
		const chosen = await ctx.ui.select(title, options);
		if (!chosen) return undefined;
		return CATALOG.find((s) => s.label === chosen)?.id;
	}

	/** Prompt for a single knob's value: preset dropdown + "Custom…". */
	async function editKnob(
		ctx: ExtensionCommandContext,
		knob: Knob,
	): Promise<void> {
		const cur = profile.params[knob.key] ?? knob.def;
		if (knob.kind === "bool") {
			const pick = await ctx.ui.select(`${knob.label} (current: ${fmt(cur)})`, [
				"true",
				"false",
			]);
			if (pick === undefined) return;
			profile.params[knob.key] = pick === "true";
		} else {
			const presetLabels = knob.presets.map(
				(v) => `${fmt(v)}${v === cur ? "  (current)" : ""}`,
			);
			const CUSTOM = "Custom…";
			const pick = await ctx.ui.select(`${knob.label} (current: ${fmt(cur)})`, [
				...presetLabels,
				CUSTOM,
			]);
			if (pick === undefined) return;
			let val: number;
			if (pick === CUSTOM) {
				const raw = await ctx.ui.input(`Enter ${knob.label}`, String(cur));
				if (raw === undefined || raw.trim() === "") return;
				val = Number(raw);
				if (!Number.isFinite(val)) {
					ctx.ui.notify(`Not a number: ${raw}`, "error");
					return;
				}
			} else {
				val = Number(pick.replace(/\s*\(current\)\s*$/, ""));
			}
			profile.params[knob.key] = knob.kind === "int" ? Math.round(val) : val;
		}
		activateManualMode();
		save();
	}

	/** Tune every knob of one sampler, one after another. */
	async function tuneSampler(
		ctx: ExtensionCommandContext,
		id: string,
	): Promise<void> {
		const def = BY_ID.get(id);
		if (!def) return;
		if (def.knobs.length === 0) {
			ctx.ui.notify(`${id} has no tunable parameters.`, "info");
			return;
		}
		for (;;) {
			const DONE = "‹ done›";
			const opts = def.knobs.map((k) => ({
				label: `${k.label}: ${fmt(profile.params[k.key] ?? k.def)}`,
				description: `default ${fmt(k.def)}`,
			}));
			const pick = await ctx.ui.select(`Tune ${id} — pick a parameter`, [
				...opts,
				DONE,
			]);
			if (pick === undefined || pick === DONE) return;
			const knob = def.knobs.find((k) => pick.startsWith(`${k.label}:`));
			if (knob) await editKnob(ctx, knob);
		}
	}

	/** Interactive chain editor: add / remove / reorder, looping until done. */
	async function editChain(ctx: ExtensionCommandContext): Promise<void> {
		for (;;) {
			const ADD = "➕ Add a sampler";
			const REMOVE = "➖ Remove a sampler";
			const UP = "⬆️  Move a sampler earlier";
			const DOWN = "⬇️  Move a sampler later";
			const DONE = "✓ Done";
			const action = await ctx.ui.select(
				`Chain: ${profile.chain.join(" → ") || "(empty)"}`,
				[ADD, REMOVE, UP, DOWN, DONE],
			);
			if (action === undefined || action === DONE) {
				save();
				refreshStatus(ctx);
				return;
			}
			if (action === ADD) {
				const id = await pickFromCatalog(
					ctx,
					"Add which sampler? (appended to the end)",
				);
				if (id) {
					activateManualMode();
					profile.chain.push(id);
					save();
				}
			} else if (action === REMOVE) {
				if (profile.chain.length === 0) continue;
				const pick = await ctx.ui.select("Remove which?", profile.chain);
				if (pick) {
					const i = profile.chain.indexOf(pick);
					if (i >= 0) {
						activateManualMode();
						profile.chain.splice(i, 1);
					}
					save();
				}
			} else if (action === UP || action === DOWN) {
				if (profile.chain.length < 2) continue;
				const pick = await ctx.ui.select(
					action === UP ? "Move earlier:" : "Move later:",
					profile.chain,
				);
				if (!pick) continue;
				const i = profile.chain.indexOf(pick);
				const j = action === UP ? i - 1 : i + 1;
				if (i >= 0 && j >= 0 && j < profile.chain.length) {
					activateManualMode();
					[profile.chain[i], profile.chain[j]] = [
						profile.chain[j],
						profile.chain[i],
					];
					save();
				}
			}
		}
	}

	async function applyPreset(ctx: ExtensionCommandContext): Promise<void> {
		const opts = PRESETS.map((p) => ({ label: p.name, description: p.blurb }));
		const pick = await ctx.ui.select("Apply a preset", opts);
		if (!pick) return;
		const preset = PRESETS.find((p) => p.name === pick);
		if (!preset) return;
		profile.chain = [...preset.chain];
		Object.assign(profile.params, preset.params);
		profile.enabled = true;
		activateManualMode();
		save();
		refreshStatus(ctx);
		ctx.ui.notify(`Applied "${preset.name}". ${summarize()}`, "info");
	}

	// --- /samplers : the main menu ------------------------------------------

	pi.registerCommand("samplers", {
		description: "Configure manual or model-selected llama.cpp samplers",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			// Allow direct subcommands, else open the menu.
			const arg = args.trim().toLowerCase();
			if (arg === "show") {
				ctx.ui.notify(detailedSummary(), "info");
				return;
			}
			if (arg === "auto") {
				setAutoMode(true, ctx);
				ctx.ui.notify(
					"Model-selected sampler routing is ON. The next prompt will be routed before answering.",
					"info",
				);
				return;
			}
			if (arg === "manual") {
				setAutoMode(false, ctx);
				ctx.ui.notify(
					FORCE_AUTO
						? "OMP_SAMPLERS_AUTO forces auto mode for this process."
						: `Manual mode. ${summarize()}`,
					"info",
				);
				return;
			}
			if (arg === "rationale" || arg.startsWith("rationale ")) {
				const setting = arg.split(/\s+/, 2)[1];
				const enabled =
					setting === "on"
						? true
						: setting === "off"
							? false
							: !profile.includeRationale;
				setRationale(enabled, ctx);
				ctx.ui.notify(
					`Router rationale ${enabled ? "ON" : "OFF (faster)"}.`,
					"info",
				);
				return;
			}
			if (arg === "preset") return applyPreset(ctx);
			if (arg === "chain") return editChain(ctx);
			if (!ctx.hasUI) {
				ctx.ui.notify(detailedSummary(), "info");
				return;
			}

			for (;;) {
				const MODE = isAutoMode()
					? "🧑 Use the manual profile"
					: "🤖 Let the model choose per prompt";
				const RATIONALE = profile.includeRationale
					? "💭 Disable router rationale (faster)"
					: "💭 Enable router rationale";
				const CHAIN = "🔗 Edit chain (add / remove / reorder)";
				const TUNE = "🎚️  Tune a sampler's parameters";
				const PRESET = "⭐ Apply a preset";
				const SHOW = "👁️  Show current config";
				const TOGGLE = profile.enabled
					? "⏻ Disable override (use server defaults)"
					: "⏻ Enable override";
				const RESET = "↺ Reset to default (dry → hill → xtc → temperature)";
				const DONE = "✓ Close";
				const choice = await ctx.ui.select(
					summarize(),
					[MODE, RATIONALE, CHAIN, TUNE, PRESET, SHOW, TOGGLE, RESET, DONE],
					{
						helpText: "↑↓ move · enter select · esc close",
					},
				);
				if (choice === undefined || choice === DONE) {
					refreshStatus(ctx);
					return;
				}
				if (choice === MODE) {
					setAutoMode(!isAutoMode(), ctx);
				} else if (choice === RATIONALE) {
					setRationale(!profile.includeRationale, ctx);
				} else if (choice === CHAIN) {
					await editChain(ctx);
				} else if (choice === TUNE) {
					const id = profile.chain.length
						? await ctx.ui.select("Tune which sampler?", profile.chain)
						: await pickFromCatalog(ctx, "Tune which sampler?");
					if (id) await tuneSampler(ctx, BY_ID.has(id) ? id : (id as string));
				} else if (choice === PRESET) {
					await applyPreset(ctx);
				} else if (choice === SHOW) {
					ctx.ui.notify(detailedSummary(), "info");
				} else if (choice === TOGGLE) {
					profile.enabled = !profile.enabled;
					if (!profile.enabled) {
						routerPending = false;
						deactivateRouterTool();
					}
					save();
					refreshStatus(ctx);
				} else if (choice === RESET) {
					profile = defaultProfile();
					activeRoute = undefined;
					routerPending = false;
					lastRoute = undefined;
					lastRouterError = undefined;
					lastRouterStats = undefined;
					deactivateRouterTool();
					save();
					refreshStatus(ctx);
					ctx.ui.notify(`Reset. ${summarize()}`, "info");
				}
			}
		},
	});

	// --- /samplers-auto : model-selected routing -----------------------------

	pi.registerCommand("samplers-auto", {
		description: "Toggle model-selected sampler routing per prompt",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const arg = args.trim().toLowerCase();
			const enable =
				arg === "on" || arg === "auto"
					? true
					: arg === "off" || arg === "manual"
						? false
						: !isAutoMode();
			setAutoMode(enable, ctx);
			ctx.ui.notify(
				enable
					? "Model-selected sampler routing is ON."
					: FORCE_AUTO
						? "OMP_SAMPLERS_AUTO forces auto mode for this process."
						: `Model-selected routing is OFF. ${summarize()}`,
				"info",
			);
		},
	});

	// --- /samplers-rationale : optional router explanation -------------------

	pi.registerCommand("samplers-rationale", {
		description: "Toggle the model router's rationale field",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const arg = args.trim().toLowerCase();
			const enabled =
				arg === "on" ? true : arg === "off" ? false : !profile.includeRationale;
			setRationale(enabled, ctx);
			ctx.ui.notify(
				`Router rationale ${enabled ? "ON" : "OFF (faster)"}.`,
				"info",
			);
		},
	});

	// --- /sampler-preset : jump straight to the preset picker ----------------

	pi.registerCommand("sampler-preset", {
		description: "Apply a ready-made sampler preset",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const arg = args.trim().toLowerCase();
			if (arg) {
				const preset = PRESETS.find((p) =>
					p.name.toLowerCase().startsWith(arg),
				);
				if (preset) {
					profile.chain = [...preset.chain];
					Object.assign(profile.params, preset.params);
					profile.enabled = true;
					activateManualMode();
					save();
					refreshStatus(ctx);
					ctx.ui.notify(`Applied "${preset.name}". ${summarize()}`, "info");
					return;
				}
			}
			if (!ctx.hasUI) {
				ctx.ui.notify(
					`Presets: ${PRESETS.map((p) => p.name).join(", ")}`,
					"info",
				);
				return;
			}
			await applyPreset(ctx);
		},
	});

	// --- /temp : quick temperature set --------------------------------------

	pi.registerCommand("temp", {
		description: "Quick-set sampling temperature",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const arg = args.trim();
			if (arg) {
				const v = Number(arg);
				if (!Number.isFinite(v)) {
					ctx.ui.notify(`Not a number: ${arg}`, "error");
					return;
				}
				profile.params.temperature = v;
				profile.enabled = true;
				activateManualMode();
				save();
				refreshStatus(ctx);
				ctx.ui.notify(`temperature = ${v}. ${summarize()}`, "info");
				return;
			}
			if (!ctx.hasUI) return;
			const knob = ALL_KNOBS.find((k) => k.key === "temperature");
			if (!knob) {
				ctx.ui.notify(
					"Temperature is not available in the sampler catalog.",
					"error",
				);
				return;
			}
			await editKnob(ctx, knob);
			refreshStatus(ctx);
			ctx.ui.notify(summarize(), "info");
		},
	});

	// --- /samplers-off : toggle -------------------------------------------------

	pi.registerCommand("samplers-off", {
		description: "Toggle the sampler override on/off (off = server defaults)",
		handler: async (_args: string, ctx: ExtensionCommandContext) => {
			profile.enabled = !profile.enabled;
			if (!profile.enabled) {
				routerPending = false;
				deactivateRouterTool();
			}
			save();
			refreshStatus(ctx);
			ctx.ui.notify(
				profile.enabled
					? `Override ON. ${summarize()}`
					: "Override OFF (server defaults).",
				"info",
			);
		},
	});
}
