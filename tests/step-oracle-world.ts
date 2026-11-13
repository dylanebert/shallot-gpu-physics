// One world-step judged against upstream's spread and its null runs, the work a hold fans out across
// worker threads (step-oracle.worker.ts): the scoring the ensemble consistency test sums, the result
// cache it reads, and the localized candidates qualify-oracle measures.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { atomicWrite } from "box3d-oracle/bin/atomic.ts";
import { oracleCacheDirectory } from "box3d-oracle/bin/oracle.ts";
import {
    encodeState,
    entityOf,
    JOINT_IMPULSES,
    type Spread,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
    tolerance as spreadTolerance,
    stepProfile,
    type Unstable,
} from "box3d-oracle/bin/step.ts";
import {
    compareResults,
    type Derived,
    type Errors,
    FLOOR,
    type Spreads,
    type WorldMeta,
} from "./step-oracle";

/** The ensemble consistency test (pyCECT, Baker et al. 2015, GMD 8:2829; UF-CAM-ECT, Milroy et al.
 * 2018, GMD 11:697), with two statistics over a scene's schedule: the count of quantities out of bound
 * summed over every world-step, and the largest error-to-tolerance ratio. NULL_RUNS independent null
 * runs, each a fresh randomly rounded upstream step standing in for the port at every world-step
 * (box3d-oracle's independentRuns, seeded apart from the bounds' runs), give each statistic's null
 * distribution. Each threshold is a quantile of it, not its maximum: the null value of rank
 * THRESHOLD_RANK from the top (the second largest), so a single null outlier does not set it. The port
 * fails the scene when either statistic exceeds its threshold.
 *
 * What that guarantees. Distribution-free, the null probability above the order statistic of rank
 * r + 1 from the top of M runs exceeds q only if at most r of M runs fall above the q-quantile:
 * P = P(Binomial(M, q) <= r). NULL_RUNS is the smallest M with P <= 0.05 at q = CONSISTENCY_RATE
 * (pyCECT's 0.5%) and r = 1, which is 947: each threshold's null exceedance probability is at most
 * 0.5% with confidence 95%, and both at once with confidence at least 90%. Unconditionally, a fresh
 * score exchangeable with the null runs' (a port whose only difference is rounding distributed as
 * Verificarlo's) exceeds one threshold with probability at most (r + 1)/(M + 1) = 2/948, and either
 * with at most 4/948, about 0.42%: rejection by the two continuous statistics only. No whole-verdict
 * false-red bound including structural checks is established. The final humanoid ensemble recorded
 * in receipt 5e1badb had discrete mismatches in 23/947 null schedules. Discrete state remains exact
 * and outside the statistics: a mismatch fails the scene. No false-pass rate for a bug follows:
 * the probes measure sensitivity, not a rate, and a single localized error up to a scene's ratio
 * threshold passes. These thresholds were fixed before any scene ran under them.
 *
 * bun run qualify-oracle --short caches each world-step's spread and null scores in box3d-oracle's
 * cache, keyed by the exact state, the oracle's identity and this harness's code, so a candidate that
 * leaves the port's states bit-equal reuses them; every run is seeded from its own key
 * (box3d-oracle's runSeed), so a cached result is the one a fresh run computes and the verdict does not
 * depend on the cache's history. */
export const CONSISTENCY_RATE = 0.005;
export const THRESHOLD_RANK = 1;
const binomialCdf = (r: number, m: number, q: number) => {
    let term = (1 - q) ** m;
    let sum = term;
    for (let k = 1; k <= r; k++) {
        term *= ((m - k + 1) / k) * (q / (1 - q));
        sum += term;
    }
    return sum;
};
export const NULL_RUNS = (() => {
    let m = THRESHOLD_RANK + 1;
    while (binomialCdf(THRESHOLD_RANK, m, CONSISTENCY_RATE) > 0.05) m++;
    return m;
})();
/** A statistic's threshold: its null values' order statistic of rank THRESHOLD_RANK from the top. */
export const threshold = (values: readonly number[]) =>
    [...values].sort((a, b) => a - b)[values.length - 1 - THRESHOLD_RANK];

/** A world-step's largest error over tolerance among its quantities. */
export const largest = (errors: Errors) => Math.max(0, ...Object.values(errors));

/** Null scores, [count, largest ratio] per run or null for a discrete mismatch, cached under the
 * oracle cache by the oracle's identity, k, the exact state, the world's meta and this harness. */
export type NullScores = ([number, number] | null)[];
const harness = createHash("sha256")
    .update(
        ["step-oracle.ts", "step-oracle-world.ts"]
            .map((f) => readFileSync(join(import.meta.dir, f), "utf8"))
            .join("\n"),
    )
    .digest("hex");
export const nullScoresKey = (
    oracle: StepOracle,
    k: number,
    scene: StepScene,
    state: StepState,
    meta: WorldMeta,
) =>
    createHash("sha256")
        .update(
            [
                oracle.identity,
                harness,
                NULL_RUNS,
                k,
                JSON.stringify(meta),
                encodeState(scene, state),
            ].join("\n"),
        )
        .digest("hex");
const nullScoresPath = (cache: string, key: string) => join(cache, "null-scores", `${key}.json`);
interface NullEnsemble {
    scores: NullScores;
    at: (string | null)[];
}
export function readNullScores(cache: string, key: string): NullEnsemble | undefined {
    const path = nullScoresPath(cache, key);
    if (!existsSync(path)) return undefined;
    const value = JSON.parse(readFileSync(path, "utf8"), (_, v) =>
        v === "Infinity" ? Infinity : v,
    );
    // Old score-only entries cannot reproduce a fresh verdict's diagnostics.
    return Array.isArray(value.scores) &&
        Array.isArray(value.at) &&
        value.scores.length === value.at.length
        ? value
        : undefined;
}
export function writeNullScores(
    cache: string,
    key: string,
    scores: NullScores,
    at: (string | null)[],
) {
    const path = nullScoresPath(cache, key);
    atomicWrite(
        path,
        JSON.stringify({ scores, at }, (_, v) => (v === Infinity ? "Infinity" : v)),
    );
}

/** A world-step's upstream spreads, the flipped ones computed once on demand and shared between the
 * port and the null runs. */
export interface Upstream {
    first: Spread;
    flipped: (decision: Unstable) => Promise<Spread>;
}

export function upstream(oracle: StepOracle, state: StepState, first: Spread, k: number): Upstream {
    const cache = new Map<string, Promise<Spread>>();
    return {
        first,
        flipped: (decision) => {
            const key = `${decision.kind} ${decision.id}`;
            let other = cache.get(key);
            if (!other)
                cache.set(
                    key,
                    (other = oracle.stepWithSpread({ ...state, flip: [entityOf(decision)] }, k)),
                );
            return other;
        },
    };
}

/** One candidate's comparison with one upstream result, or the discrete mismatch that prevents it. */
export type Scored = {
    exceed: number;
    result: StepResult;
    errors: Errors;
    derived: Derived;
    flipped: boolean;
    excluded: boolean;
    exclusionTried: boolean;
    unstable: string[];
    unmatched: number;
};

/** A port's, or a stand-in's, quantities out of bound at one world-step: the least over upstream's
 * step, its steps with an ill-conditioned decision's other side (box3d-oracle's `unstable`), and,
 * where a randomly rounded run took a decision's other side, the step held to the tolerance over every
 * run (excluded). A candidate whose discrete state differs is not counted; if none matches, the
 * discrete mismatch is returned. */
export async function score(
    compareTo: (result: StepResult, errors: Errors, spread: Spreads, derived: Derived) => void,
    { first, flipped }: Upstream,
    k: number,
): Promise<Scored | string> {
    const evaluate = (result: StepResult, spread: Spreads) => {
        const errors: Errors = {};
        const derived: Derived = {
            above: false,
            ratio: 1,
            where: "",
            values: 0,
            aboveValues: 0,
            exceed: 0,
            models: {},
            aboveModels: {},
            worst: {},
        };
        try {
            compareTo(result, errors, spread, derived);
        } catch (error) {
            return (error as Error).message;
        }
        return { result, errors, derived };
    };
    const unstable = [...new Set(first.unstable.map((d) => d.kind))];
    const direct = evaluate(first.result, { bounds: first.kept, k });
    let best: Scored | string =
        typeof direct === "string"
            ? direct
            : {
                  ...direct,
                  exceed: direct.derived.exceed,
                  flipped: false,
                  excluded: false,
                  exclusionTried: false,
                  unstable,
                  unmatched: first.unmatched,
              };
    const better = (c: Scored) => typeof best === "string" || c.exceed < best.exceed;
    if (typeof best !== "string" && best.exceed === 0) return best;
    for (const decision of first.unstable) {
        const other = await flipped(decision);
        const c = evaluate(other.result, { bounds: other.kept, k });
        if (typeof c === "string") continue;
        const candidate = {
            ...c,
            exceed: c.derived.exceed,
            flipped: true,
            excluded: false,
            exclusionTried: false,
            unstable,
            unmatched: first.unmatched,
        };
        if (better(candidate)) best = candidate;
        if (candidate.exceed === 0) return candidate;
    }
    const justified = first.unstable.filter((d) => d.otherSideRuns > 0);
    if (justified.length > 0) {
        const c = evaluate(first.result, { bounds: first.all(), k });
        if (typeof c !== "string") {
            const candidate = {
                ...c,
                exceed: c.derived.exceed,
                flipped: false,
                excluded: true,
                exclusionTried: true,
                unstable: [...new Set(justified.map((d) => d.kind))],
                unmatched: first.unmatched,
            };
            if (better(candidate)) best = candidate;
            else if (typeof best !== "string") best.exclusionTried = true;
        }
    }
    return best;
}

/** A null run's world-step ratio above which its inputs and outcome are written out for study. */
export const NULL_EXTREME = 10;
const extremes = new Map<StepScene, number>();
export function dumpExtreme(
    event: Record<string, unknown> & {
        scene: StepScene;
        state: StepState;
        upstream: Spread;
        chosen: StepResult;
        stand: StepResult;
    },
) {
    const { scene, state, upstream: up, ...rest } = event;
    const key = Object.values(event.worst as Record<string, string>)[0]?.split(",")[0];
    const path = join(
        oracleCacheDirectory(),
        "null-extremes",
        `${event.step}-${event.world}-${event.run}.json`,
    );
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(
        path,
        JSON.stringify(
            {
                ...rest,
                request: encodeState(scene, state),
                scene,
                direct: up.result,
                bounds: {
                    kept: Object.fromEntries(
                        [...up.kept.values, ...up.kept.vectors].filter(([k]) => key?.startsWith(k)),
                    ),
                    all: Object.fromEntries(
                        [...up.all().values, ...up.all().vectors].filter(([k]) =>
                            key?.startsWith(k),
                        ),
                    ),
                },
                unstable: up.unstable,
                runsKept: up.runsKept,
            },
            (_, v) => (typeof v === "bigint" ? v.toString() : v),
        ),
    );
    // Not stdout: a remote judge's stdout carries its scores.
    console.error(`NULL EXTREME ${path}`);
}

/** One localized probe: a single quantity at one world-step of world 0 set to upstream's value plus
 * 0.01 (negative control), 2, 10 and 100 times its tolerance (along x for a vector). Only the readback changes. A world-step
 * offers, per place, its candidate with the largest tolerance over the floor (`high`, ratio that
 * ratio) and its first on the floor (`floor`); the hold picks among them. */
export interface Localized {
    place: string;
    kind: "high" | "floor";
    step: number;
    key: string;
    tolerance: number;
    model: string;
    cleanExceed: number;
    cleanRatio: number;
    multiples: {
        m: number;
        exceed: number;
        ratio: number;
        count?: number;
        largest?: number;
        caughtBy?: string;
    }[];
}
export const MULTIPLES = [0.01, 2, 10, 100];

export function localizedVerdict(
    probe: Localized,
    held: { threshold: number; ratioThreshold: number },
): Localized {
    return {
        ...probe,
        multiples: probe.multiples.map((m) => {
            // Require the injected world-step alone to cross the schedule's threshold, from a
            // clean world-step that did not already cross it. No other step can catch this probe.
            const count = m.exceed;
            const largestRatio = m.ratio;
            return {
                ...m,
                count,
                largest: largestRatio,
                caughtBy:
                    [
                        probe.cleanExceed <= held.threshold && count > held.threshold
                            ? "count"
                            : "",
                        probe.cleanRatio <= held.ratioThreshold &&
                        largestRatio > held.ratioThreshold
                            ? "ratio"
                            : "",
                    ]
                        .filter(Boolean)
                        .join("+") || "missed",
            };
        }),
    };
}

/** A world-step's localized candidates, each with its tampered scores. */
export type LocalizedCandidate = Omit<Localized, "step" | "cleanExceed" | "cleanRatio"> & {
    ratio: number;
};

async function localizedCandidates(
    meta: WorldMeta,
    port: StepResult,
    up: Upstream,
    k: number,
): Promise<LocalizedCandidate[]> {
    const rn = up.first.result;
    const kept = up.first.kept;
    const floor = (x: number[]) => FLOOR * Math.max(1, Math.hypot(...x));
    const tol = (key: string, x: number[], vector: boolean) => {
        const b = vector ? kept.vectors.get(key) : kept.values.get(key);
        const spread = b ? spreadTolerance(b, k) : 0;
        return {
            tolerance: Math.max(floor(x), spread),
            ratio: spread / floor(x),
            model: b?.model ?? "none",
        };
    };
    type Candidate = {
        place: string;
        key: string;
        tolerance: number;
        ratio: number;
        model: string;
        apply: (p: StepResult, delta: number) => void;
    };
    const candidates: Candidate[] = [];
    rn.bodies.forEach((b, i) => {
        if (!meta.dynamic[i]) return;
        const t = tol(`bodies.${i}.linearVelocity`, b.linearVelocity, true);
        candidates.push({
            place: "body linear velocity",
            key: `bodies.${i}.linearVelocity`,
            ...t,
            apply: (p, d) => {
                p.bodies[i].linearVelocity = [
                    b.linearVelocity[0] + d,
                    b.linearVelocity[1],
                    b.linearVelocity[2],
                ];
            },
        });
    });
    rn.joints.forEach((j, i) => {
        const names: readonly string[] = JOINT_IMPULSES[meta.jointKinds[i]];
        const members = names
            .map((n, m) => [n, m] as const)
            .filter(([n]) => n.startsWith("linearImpulse.") || n.startsWith("perpImpulse."));
        if (members.length === 0) return;
        const base = members[0][0].split(".")[0];
        const x = members.map(([, m]) => j.impulses[m]);
        const t = tol(`joints.${i}.impulses.${base}`, x, true);
        candidates.push({
            place: "joint impulse",
            key: `joints.${i}.impulses.${base}`,
            ...t,
            apply: (p, d) => {
                p.joints[i].impulses = j.impulses.map((v, m) => (m === members[0][1] ? v + d : v));
            },
        });
    });
    rn.contacts.forEach((c, n) => {
        const point = c.manifold?.points[0];
        if (!point) return;
        const key = `contacts.${c.id}.manifold.points.0.normalImpulse`;
        const t = tol(key, [point.normalImpulse], false);
        candidates.push({
            place: "contact normal impulse",
            key,
            ...t,
            apply: (p, d) => {
                p.contacts[n].manifold!.points[0].normalImpulse = point.normalImpulse + d;
            },
        });
    });
    const out: LocalizedCandidate[] = [];
    for (const place of ["body linear velocity", "joint impulse", "contact normal impulse"]) {
        const of = candidates.filter((c) => c.place === place);
        if (of.length === 0) continue;
        const high = of.reduce((a, b) => (b.ratio > a.ratio ? b : a));
        const onFloor = of.find((c) => c.ratio < 1);
        for (const [c, kind] of [
            [high, "high"],
            [onFloor, "floor"],
        ] as const) {
            if (!c || (kind === "high" && !(c.ratio > 1))) continue;
            const multiples = [];
            for (const m of MULTIPLES) {
                const tampered: StepResult = structuredClone(port);
                c.apply(tampered, m * c.tolerance);
                const scored = await score(
                    (result, errors, spread, derived) =>
                        compareResults(meta, tampered, result, errors, spread, derived),
                    up,
                    k,
                );
                multiples.push(
                    typeof scored === "string"
                        ? { m, exceed: Infinity, ratio: Infinity }
                        : { m, exceed: scored.exceed, ratio: largest(scored.errors) },
                );
            }
            out.push({
                place,
                kind,
                key: c.key,
                tolerance: c.tolerance,
                model: c.model,
                ratio: c.ratio,
                multiples,
            });
        }
    }
    return out;
}

/** One distinct state for the oracle to judge: the state, the world's meta and the schedule's k,
 * and every world's port result from it (worlds that share a state share its spread and null runs,
 * while their port results may differ); `localized` asks for the first port's localized candidates. */
export interface WorldStepTask {
    step: number;
    world: number;
    state: StepState;
    meta: WorldMeta;
    ports: StepResult[];
    k: number;
    localized: boolean;
}

/** A Scored without its result, which a judged world-step need not return. */
export type ScoreSummary = Omit<Scored, "result">;

/** A judged state: each port's score or its discrete mismatch and whether a flipped step it chose
 * changed a contact cache the next state reads (the hold records states from the direct step), each
 * null run's score and where its largest ratio fell, the localized candidates,
 * and where its time went. */
export interface WorldStepScore {
    scored: (ScoreSummary | string)[];
    cacheDiverges: boolean[];
    nulls: NullScores;
    nullAt: (string | null)[];
    candidates: LocalizedCandidate[];
    time: { stochastic: number; scoring: number };
    profile: Record<string, number>;
}

/** Judges one world-step against upstream's spread and NULL_RUNS null runs, reading and writing the
 * result cache under `cache` if given. */
export async function judge(
    oracle: StepOracle,
    scene: StepScene,
    task: WorldStepTask,
    cache?: string,
): Promise<WorldStepScore> {
    const { state, meta, ports, k } = task;
    const before = { ...stepProfile };
    const started = performance.now();
    const nullKey = cache ? nullScoresKey(oracle, k, scene, state, meta) : undefined;
    const cachedNulls = cache && nullKey ? readNullScores(cache, nullKey) : undefined;
    const [first, stands] = await Promise.all([
        oracle.stepWithSpread(state, k),
        cachedNulls ? undefined : oracle.independentRuns(state, NULL_RUNS),
    ]);
    const stochastic = performance.now() - started;
    const up = upstream(oracle, state, first, k);
    const scored: (Scored | string)[] = [];
    for (const port of ports)
        scored.push(
            await score(
                (result, errors, spread, derived) =>
                    compareResults(meta, port, result, errors, spread, derived),
                up,
                k,
            ),
        );
    const nullAt: (string | null)[] = cachedNulls?.at ?? new Array(NULL_RUNS).fill(null);
    let nulls = cachedNulls?.scores;
    if (!nulls) {
        nulls = [];
        for (const stand of stands!) {
            const nulled = await score(
                (result, errors, spread, derived) =>
                    compareResults(meta, stand, result, errors, spread, derived),
                up,
                k,
            );
            if (typeof nulled === "string") {
                nulls.push(null);
                continue;
            }
            const r = largest(nulled.errors);
            nulls.push([nulled.exceed, r]);
            const worst = Object.entries(nulled.errors).sort((x, y) => y[1] - x[1])[0];
            if (worst)
                nullAt[nulls.length - 1] =
                    `${worst[0]} at ${nulled.derived.worst[worst[0]]}, ${nulled.excluded ? "excluded" : nulled.flipped ? "flipped" : "direct"}`;
            if (r > NULL_EXTREME && r > (extremes.get(scene) ?? 0)) {
                extremes.set(scene, r);
                dumpExtreme({
                    step: task.step,
                    world: task.world,
                    run: nulls.length - 1,
                    ratio: r,
                    worst: nulled.derived.worst,
                    scene,
                    state,
                    upstream: first,
                    chosen: nulled.result,
                    stand,
                    k,
                    excluded: nulled.excluded,
                    flipped: nulled.flipped,
                });
            }
        }
        if (cache && nullKey) writeNullScores(cache, nullKey, nulls, nullAt);
    }
    const caches = (r: StepResult) => JSON.stringify(r.contacts.map((c) => [c.id, c.cache]));
    const cacheDiverges = scored.map(
        (s) => typeof s !== "string" && s.flipped && caches(s.result) !== caches(first.result),
    );
    const candidates =
        task.localized && typeof scored[0] !== "string"
            ? await localizedCandidates(meta, ports[0], up, k)
            : [];
    const profile = Object.fromEntries(
        Object.entries(stepProfile).map(([key, v]) => [
            key,
            v - before[key as keyof typeof before],
        ]),
    );
    return {
        scored: scored.map((s) => {
            if (typeof s === "string") return s;
            const { result: _, ...rest } = s;
            return rest;
        }),
        cacheDiverges,
        nulls,
        nullAt,
        candidates,
        time: { stochastic, scoring: performance.now() - started - stochastic },
        profile,
    };
}

/** A judge's line on its pipe: JSON that keeps -0, non-finite numbers and bigints. */
export const toWire = (value: unknown) =>
    JSON.stringify(value, (_, v) =>
        typeof v === "bigint"
            ? `\u0000big${v}`
            : typeof v === "number" && (Object.is(v, -0) || !Number.isFinite(v))
              ? `\u0000num${Object.is(v, -0) ? "-0" : String(v)}`
              : v,
    );
export const fromWire = (line: string): unknown =>
    JSON.parse(line, (_, v) =>
        typeof v === "string" && v.startsWith("\u0000big")
            ? BigInt(v.slice(4))
            : typeof v === "string" && v.startsWith("\u0000num")
              ? Number(v.slice(4))
              : v,
    );
