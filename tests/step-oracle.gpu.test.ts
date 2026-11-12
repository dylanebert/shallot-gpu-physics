import { afterAll, expect, setDefaultTimeout, test } from "bun:test";
import { createHash } from "node:crypto";
import {
    cpSync,
    existsSync,
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    renameSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { oracleCacheDirectory } from "box3d-oracle/bin/oracle.ts";
import {
    encodeState,
    entityOf,
    familyQuantile,
    JOINT_IMPULSES,
    resetStepProfile,
    type Spread,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
    tolerance as spreadTolerance,
    stepProfile,
    type Unstable,
} from "box3d-oracle/bin/step.ts";
import { ACTION_COUNT, type BatchRows, CartpoleBatch, HumanoidBatch, RagdollBatch } from "../src";
import { PhysicsBatch } from "../src/batch";
import { cartpoleRows } from "../src/cartpole";
import { CONTACT_FLOATS } from "../src/contacts";
import {
    conjugate,
    humanoidModel,
    humanoidRows,
    parts,
    qmul,
    swingAngle,
    twistAngle,
} from "../src/humanoid";
import { ragdollRows } from "../src/ragdoll";
import { BODY_FLOATS, type SceneRows } from "../src/scene";
import {
    BOX3D_SHA,
    cartpoleScene,
    compare,
    compareMass,
    compareResults,
    type Derived,
    type Errors,
    FLOOR,
    humanoidScene,
    openStepOracle,
    portResult,
    portState,
    quantitiesPerStep,
    ragdollScene,
    type Spreads,
    type WorldMeta,
} from "./step-oracle";

// `bun run test` holds each scene over a short schedule; `bun run qualify-oracle` (QUALIFY_ORACLE=1)
// over its full one with every probe, its printed JSON recorded in the commit that changes the port,
// the oracle or the statistics. Each schedule has its own N and k and its own null runs: the scenes
// are judged by an ensemble consistency test (NULL_RUNS, below), since box3d-oracle's bounds guarantee
// per quantity, not over a schedule. Building the step lane fetches official Box3D once into box3d-oracle's cache.
const QUALIFY = process.env.QUALIFY_ORACLE === "1";
/** qualify-oracle's scene holds also measure localized sensitivity (localizedProbe). */
const LOCALIZED = QUALIFY || process.env.STEP_ORACLE_LOCALIZED === "1";
const schedule = (short: number, full: number) => (QUALIFY ? full : short);
setDefaultTimeout(QUALIFY ? 14_400_000 : 600_000);

const WORLDS = 4;

/** The excluded share of a scene's world-steps above which the oracle is too weak there, fixed with
 * the rule: past it the hold stops rather than widening anything. */
const EXCLUSION_GUARD = 0.01;

/** The ensemble consistency test (pyCECT, Baker et al. 2015, GMD 8:2829; UF-CAM-ECT, Milroy et al.
 * 2018, GMD 11:697): a scene's statistic is its count of quantities out of bound, summed over every
 * world-step of its schedule. NULL_RUNS independent null runs, each a fresh randomly rounded upstream
 * step standing in for the port at every world-step (box3d-oracle's independentRuns, seeded outside the
 * bounds' runs), give the count's null distribution. The port fails the scene when its count exceeds
 * the largest null count, the order statistic whose null exceedance probability is at most
 * CONSISTENCY_RATE (pyCECT's 0.5%) at confidence 0.95 with no assumption on the distribution:
 * P(that probability > CONSISTENCY_RATE) = (1 - CONSISTENCY_RATE)^NULL_RUNS <= 0.05, which fixes
 * NULL_RUNS = ceil(ln 0.05 / ln 0.995) = 598. Fixed before any scene ran under it. Discrete state is
 * still held exactly and outside the count: a mismatch fails the scene. bun run test caches each
 * world-step's spread and null scores in box3d-oracle's cache, keyed by the exact state, the oracle's
 * identity and this harness's code, so a land that leaves the port's states bit-equal reuses them;
 * every run is seeded from its own key (box3d-oracle's runSeed), so a cached result is the one a
 * fresh run computes and the verdict does not depend on the cache's history. */
const CONSISTENCY_RATE = 0.005;
// The second statistic, calibrated the same way: the largest error-to-tolerance ratio over the
// schedule, failing above the largest of the null runs' maxima. Each keeps 0.5%; a consistent port
// fails a scene with probability at most 1% by the union bound.
const NULL_RUNS = Math.ceil(Math.log(0.05) / Math.log(1 - CONSISTENCY_RATE));

/** A world-step's largest error over tolerance among its quantities. */
const largest = (errors: Errors) => Math.max(0, ...Object.values(errors));

/** Null scores, [count, largest ratio] per run or null for a discrete mismatch, cached under the
 * oracle cache by the oracle's identity, k, the exact state, the world's meta and this harness. */
type NullScores = ([number, number] | null)[];
const harness = createHash("sha256")
    .update(
        ["step-oracle.ts", "step-oracle.gpu.test.ts"]
            .map((f) => readFileSync(join(import.meta.dir, f), "utf8"))
            .join("\n"),
    )
    .digest("hex");
const nullScoresKey = (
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
/** bun run test's result cache, under box3d-oracle's: spreads/ and null-scores/. */
const RESULTS = join(oracleCacheDirectory(), "step-oracle-results");
/** qualify-oracle's own result cache, new each run and removed after it, so each distinct world-step
 * (a scene's worlds that share actions share states) is computed once and the run stays cold. */
const QUALIFY_RESULTS = QUALIFY ? mkdtempSync(join(tmpdir(), "qualify-oracle-")) : undefined;
if (QUALIFY_RESULTS) afterAll(() => rmSync(QUALIFY_RESULTS, { recursive: true, force: true }));
const nullScoresPath = (cache: string, key: string) => join(cache, "null-scores", `${key}.json`);
function readNullScores(cache: string, key: string): NullScores | undefined {
    const path = nullScoresPath(cache, key);
    return existsSync(path)
        ? JSON.parse(readFileSync(path, "utf8"), (_, v) => (v === "Infinity" ? Infinity : v))
        : undefined;
}
function writeNullScores(cache: string, key: string, scores: NullScores) {
    const path = nullScoresPath(cache, key);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(
        `${path}.tmp`,
        JSON.stringify(scores, (_, v) => (v === Infinity ? "Infinity" : v)),
    );
    renameSync(`${path}.tmp`, path);
}

/** A world-step's upstream spreads, the flipped ones computed once on demand and shared between the
 * port and the null runs. */
interface Upstream {
    first: Spread;
    flipped: (decision: Unstable) => Promise<Spread>;
}

function upstream(oracle: StepOracle, state: StepState, first: Spread, k: number): Upstream {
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
type Scored = {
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
async function score(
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

interface Held {
    /** Each quantity's largest error over its tolerance. */
    errors: Errors;
    /** World-steps with an ill-conditioned decision, per branch, and those excluded, per branch. */
    reported: Record<string, number>;
    excluded: Record<string, number>;
    excludedSteps: number;
    otherSide: number;
    /** Decision occurrences present in only one of a baseline and a randomly rounded run, summed. */
    unmatched: number;
    /** World-steps whose derived tolerance exceeded the floor somewhere, and the largest ratio. */
    aboveFloor: number;
    /** Compared values, and those whose derived tolerance exceeded the floor. */
    values: number;
    aboveValues: number;
    /** Compared quantities by the model their bound took, over all and above the floor. */
    models: Record<string, number>;
    aboveModels: Record<string, number>;
    /** The schedule's N (quantitiesPerStep times steps and worlds) and its Bonferroni quantile. */
    quantities: number;
    k: number;
    /** The consistency test: the port's count of quantities out of bound and its discrete mismatches,
     * the first 20 world-steps that contributed to either, each null run's count and mismatches, and
     * the threshold, the largest null count. */
    count: number;
    discrete: number;
    at: string[];
    nullCounts: number[];
    nullDiscrete: number[];
    threshold: number;
    /** The second statistic: the port's largest error-to-tolerance ratio and where, each null run's,
     * and its threshold, the largest null maximum. */
    ratio: number;
    ratioAt: string;
    nullRatios: number[];
    ratioThreshold: number;
    /** Wall time by part, in ms: the port's step dispatch, readbacks of its rows (with the GPU's wait),
     * building the step lane's states, the stochastic runs (a spread's 299 and the 598 null runs, with
     * their encoding, decoding and bounds), and scoring the port and the null runs; and the oracle's
     * own split of the stochastic part (box3d-oracle's stepProfile). */
    timing: { port: number; readback: number; state: number; stochastic: number; scoring: number };
    oracleProfile: Record<string, number>;
    /** Where each null run's largest ratio occurred, with its bound model and comparison path. */
    nullRatioAt: string[];
    /** The port's two largest world-step ratios, to judge a localized probe at one world-step. */
    topRatios: { step: number; world: number; ratio: number }[];
    /** Localized sensitivity, measured, not gated (see localizedProbe), and per place the largest
     * tolerance over the floor its high-tolerance probe has followed. */
    localized: Localized[];
    highRatios: Record<string, number>;
    consistent: boolean;
    maxRatio: number;
    where: string;
}

async function hold(
    rows: SceneRows,
    scene: StepScene,
    batch: PhysicsBatch,
    steps: number,
    force: (step: number, world: number) => number,
    /** For tests that perturb the port's rows after a step, before they are held. */
    tamper?: (step: number, after: BatchRows) => void,
    /** Before a step's state is read: the humanoid writes its actions and encodes its motors, so
     * the rows carry the torques the step applies. */
    prepare?: (step: number) => void,
    /** The result cache's directory: bun run test's, or qualify-oracle's for one run. */
    cache: string | undefined = QUALIFY_RESULTS ?? RESULTS,
    /** Measure localized sensitivity in world 0 (qualify-oracle's scene holds). */
    localized = false,
): Promise<Held> {
    const oracle = await openStepOracle(
        BOX3D_SHA,
        scene,
        undefined,
        cache ? { cache: join(cache, "spreads") } : {},
    );
    resetStepProfile();
    const held: Held = {
        errors: {},
        reported: {},
        excluded: {},
        excludedSteps: 0,
        otherSide: 0,
        unmatched: 0,
        aboveFloor: 0,
        values: 0,
        aboveValues: 0,
        models: {},
        aboveModels: {},
        quantities: 0,
        k: 0,
        count: 0,
        discrete: 0,
        at: [],
        nullCounts: new Array(NULL_RUNS).fill(0),
        nullDiscrete: new Array(NULL_RUNS).fill(0),
        threshold: 0,
        ratio: 0,
        ratioAt: "",
        nullRatios: new Array(NULL_RUNS).fill(0),
        ratioThreshold: 0,
        nullRatioAt: new Array(NULL_RUNS).fill(""),
        timing: { port: 0, readback: 0, state: 0, stochastic: 0, scoring: 0 },
        oracleProfile: {},
        topRatios: [],
        localized: [],
        highRatios: {},
        consistent: false,
        maxRatio: 1,
        where: "",
    };
    try {
        const mass: Errors = {};
        compareMass(rows, oracle, mass);
        expect(mass["body mass"]).toBeLessThanOrEqual(FLOOR);
        const previous = Array.from({ length: WORLDS }, () => oracle.initial);
        for (let step = 1; step <= steps; step++) {
            const forces = Array.from({ length: WORLDS }, (_, w) => force(step, w));
            if (batch instanceof CartpoleBatch)
                batch.device.queue.writeBuffer(batch.forces, 0, Float32Array.from(forces));
            let mark = performance.now();
            const lap = (part: keyof Held["timing"]) => {
                const now = performance.now();
                held.timing[part] += now - mark;
                mark = now;
            };
            prepare?.(step);
            const before = await batch.rows();
            lap("readback");
            const states = forces.map((f, w) => portState(rows, before, w, f, previous[w]));
            lap("state");
            if (step === 1) {
                held.quantities = quantitiesPerStep(rows, before) * steps * WORLDS;
                held.k = familyQuantile(held.quantities);
            }
            batch.step();
            lap("port");
            const after = await batch.rows();
            lap("readback");
            tamper?.(step, after);
            for (let w = 0; w < WORLDS; w++) {
                lap("scoring");
                const { meta } = portResult(rows, after, w);
                const nullKey = cache
                    ? nullScoresKey(oracle, held.k, scene, states[w], meta)
                    : undefined;
                const cachedNulls = cache && nullKey ? readNullScores(cache, nullKey) : undefined;
                const [first, stands] = await Promise.all([
                    oracle.stepWithSpread(states[w], held.k),
                    cachedNulls ? undefined : oracle.independentRuns(states[w], NULL_RUNS),
                ]);
                lap("stochastic");
                const up = upstream(oracle, states[w], first, held.k);
                const scored = await score(
                    (result, errors, spread, derived) =>
                        compare(rows, after, w, result, errors, spread, derived),
                    up,
                    held.k,
                );
                // The null runs: each stand-in held as the port is, its count and largest ratio its own.
                let nulls = cachedNulls;
                if (!nulls) {
                    nulls = [];
                    for (const stand of stands!) {
                        const nulled = await score(
                            (result, errors, spread, derived) =>
                                compareResults(meta, stand, result, errors, spread, derived),
                            up,
                            held.k,
                        );
                        nulls.push(
                            typeof nulled === "string"
                                ? null
                                : [nulled.exceed, largest(nulled.errors)],
                        );
                        if (typeof nulled !== "string") {
                            const j = nulls.length - 1;
                            const r = largest(nulled.errors);
                            if (r > held.nullRatios[j]) {
                                const worst = Object.entries(nulled.errors).sort(
                                    (x, y) => y[1] - x[1],
                                )[0];
                                held.nullRatioAt[j] =
                                    `step ${step}, world ${w}, ${worst[0]} at ${nulled.derived.worst[worst[0]]}, ${nulled.excluded ? "excluded" : nulled.flipped ? "flipped" : "direct"}`;
                            }
                            if (r > NULL_EXTREME && r > (extremes.get(scene) ?? 0)) {
                                extremes.set(scene, r);
                                dumpExtreme({
                                    step,
                                    world: w,
                                    run: j,
                                    ratio: r,
                                    worst: nulled.derived.worst,
                                    scene,
                                    state: states[w],
                                    upstream: first,
                                    chosen: nulled.result,
                                    stand,
                                    k: held.k,
                                    excluded: nulled.excluded,
                                    flipped: nulled.flipped,
                                });
                            }
                        }
                    }
                    if (cache && nullKey) writeNullScores(cache, nullKey, nulls);
                }
                nulls.forEach((n, j) => {
                    if (n === null) held.nullDiscrete[j]++;
                    else {
                        held.nullCounts[j] += n[0];
                        held.nullRatios[j] = Math.max(held.nullRatios[j], n[1]);
                    }
                });
                if (typeof scored === "string") {
                    held.discrete++;
                    if (held.at.length < 20) held.at.push(`step ${step}, world ${w}: ${scored}`);
                    previous[w] = first.result;
                    continue;
                }
                held.count += scored.exceed;
                held.topRatios.push({ step, world: w, ratio: largest(scored.errors) });
                held.topRatios.sort((x, y) => y.ratio - x.ratio);
                held.topRatios.length = Math.min(2, held.topRatios.length);
                if (localized && w === 0)
                    await localizedProbe(
                        held,
                        step,
                        steps,
                        meta,
                        portResult(rows, after, w).result,
                        up,
                        scored,
                    );
                if (largest(scored.errors) > held.ratio) {
                    held.ratio = largest(scored.errors);
                    const worst = Object.entries(scored.errors).sort((x, y) => y[1] - x[1])[0];
                    held.ratioAt = `step ${step}, world ${w}, ${worst[0]} at ${scored.derived.worst[worst[0]]}`;
                }
                if (scored.exceed > 0 && held.at.length < 20) {
                    const worst = Object.entries(scored.errors).sort((x, y) => y[1] - x[1])[0];
                    held.at.push(
                        `step ${step}, world ${w}: ${scored.exceed} out of bound${scored.flipped ? " (flipped)" : ""}${scored.excluded ? " (excluded)" : scored.exclusionTried ? " (exclusion tried)" : ""}, worst ${worst[0]} ${worst[1]} times its tolerance at ${scored.derived.worst[worst[0]]}`,
                    );
                }
                for (const kind of scored.unstable)
                    held.reported[kind] = (held.reported[kind] ?? 0) + 1;
                if (scored.excluded) {
                    held.excludedSteps++;
                    for (const kind of scored.unstable)
                        held.excluded[kind] = (held.excluded[kind] ?? 0) + 1;
                }
                if (scored.flipped) held.otherSide++;
                held.unmatched += scored.unmatched;
                if (scored.derived.above) held.aboveFloor++;
                held.values += scored.derived.values;
                held.aboveValues += scored.derived.aboveValues;
                for (const [model, n] of Object.entries(scored.derived.models))
                    held.models[model] = (held.models[model] ?? 0) + n;
                for (const [model, n] of Object.entries(scored.derived.aboveModels))
                    held.aboveModels[model] = (held.aboveModels[model] ?? 0) + n;
                if (scored.derived.ratio > held.maxRatio) {
                    held.maxRatio = scored.derived.ratio;
                    held.where = `step ${step}, world ${w}, ${scored.derived.where}`;
                }
                for (const [name, error] of Object.entries(scored.errors))
                    held.errors[name] = Math.max(held.errors[name] ?? 0, error);
                previous[w] = scored.result;
            }
            lap("scoring");
        }
    } finally {
        oracle.close();
    }
    held.oracleProfile = { ...stepProfile };
    held.threshold = Math.max(...held.nullCounts);
    held.ratioThreshold = Math.max(...held.nullRatios);
    // A localized probe changes one world-step's comparison and no state (it edits the readback, not
    // the GPU rows), so its schedule's null runs, and thresholds, are this hold's.
    for (const probe of held.localized)
        for (const m of probe.multiples) {
            const elsewhere =
                held.topRatios.find((t) => t.step !== probe.step || t.world !== 0)?.ratio ?? 0;
            m.count = held.count - probe.cleanExceed + m.exceed;
            m.largest = Math.max(elsewhere, m.ratio);
            m.caughtBy =
                [
                    m.count > held.threshold ? "count" : "",
                    m.largest > held.ratioThreshold ? "ratio" : "",
                ]
                    .filter(Boolean)
                    .join("+") || "missed";
        }
    // The exclusion guard, fixed with the rule, still bounds how much of a scene may be excluded.
    held.consistent =
        held.discrete === 0 &&
        held.count <= held.threshold &&
        held.ratio <= held.ratioThreshold &&
        held.excludedSteps <= EXCLUSION_GUARD * steps * WORLDS;
    return held;
}

/** A null run's world-step ratio above which its inputs and outcome are written out for study. */
const NULL_EXTREME = 10;
const extremes = new Map<StepScene, number>();
function dumpExtreme(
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
    console.log(`NULL EXTREME ${path}`);
}

/** One localized probe: a single quantity at one world-step of world 0 set to upstream's value plus
 * 2, 10 and 100 times its tolerance (along x for a vector), the readback alone changed. */
interface Localized {
    place: string;
    kind: "high" | "floor";
    step: number;
    key: string;
    tolerance: number;
    model: string;
    cleanExceed: number;
    multiples: {
        m: number;
        exceed: number;
        ratio: number;
        count?: number;
        largest?: number;
        caughtBy?: string;
    }[];
}
const MULTIPLES = [2, 10, 100];

async function localizedProbe(
    held: Held,
    step: number,
    steps: number,
    meta: WorldMeta,
    port: StepResult,
    up: Upstream,
    clean: Scored,
) {
    const rn = up.first.result;
    const kept = up.first.kept;
    const floor = (x: number[]) => FLOOR * Math.max(1, Math.hypot(...x));
    const tol = (key: string, x: number[], vector: boolean) => {
        const b = vector ? kept.vectors.get(key) : kept.values.get(key);
        const spread = b ? spreadTolerance(b, held.k) : 0;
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
            .map((n, k) => [n, k] as const)
            .filter(([n]) => n.startsWith("linearImpulse.") || n.startsWith("perpImpulse."));
        if (members.length === 0) return;
        const base = members[0][0].split(".")[0];
        const x = members.map(([, k]) => j.impulses[k]);
        const t = tol(`joints.${i}.impulses.${base}`, x, true);
        candidates.push({
            place: "joint impulse",
            key: `joints.${i}.impulses.${base}`,
            ...t,
            apply: (p, d) => {
                p.joints[i].impulses = j.impulses.map((v, k) => (k === members[0][1] ? v + d : v));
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
    for (const place of ["body linear velocity", "joint impulse", "contact normal impulse"]) {
        const of = candidates.filter((c) => c.place === place);
        if (of.length === 0) continue;
        const high = of.reduce((a, b) => (b.ratio > a.ratio ? b : a));
        const run = async (c: Candidate, kind: "high" | "floor") => {
            const multiples = [];
            for (const m of MULTIPLES) {
                const tampered: StepResult = structuredClone(port);
                c.apply(tampered, m * c.tolerance);
                const scored = await score(
                    (result, errors, spread, derived) =>
                        compareResults(meta, tampered, result, errors, spread, derived),
                    up,
                    held.k,
                );
                multiples.push(
                    typeof scored === "string"
                        ? { m, exceed: Infinity, ratio: Infinity }
                        : { m, exceed: scored.exceed, ratio: largest(scored.errors) },
                );
            }
            const entry: Localized = {
                place,
                kind,
                step,
                key: c.key,
                tolerance: c.tolerance,
                model: c.model,
                cleanExceed: clean.exceed,
                multiples,
            };
            held.localized = held.localized.filter((l) => !(l.place === place && l.kind === kind));
            held.localized.push(entry);
        };
        // The high-tolerance probe follows the largest tolerance over the floor seen so far.
        if (high.ratio > (held.highRatios[place] ?? 1)) {
            held.highRatios[place] = high.ratio;
            await run(high, "high");
        }
        const onFloor = of.find((c) => c.ratio < 1);
        if (
            onFloor &&
            step >= Math.ceil(steps / 2) &&
            !held.localized.some((l) => l.place === place && l.kind === "floor")
        )
            await run(onFloor, "floor");
    }
}

/** A probe's consistency test: its count and discrete mismatches against its threshold. */
const probeSummary = (held: Held) => ({
    count: held.count,
    discrete: held.discrete,
    threshold: held.threshold,
    ratio: held.ratio,
    ratioAt: held.ratioAt,
    ratioThreshold: held.ratioThreshold,
    consistent: held.consistent,
    at: held.at.slice(0, 3),
});

/** The held JSON without the null counts' full list: their summary. */
const summary = (held: Held) => {
    const sorted = [...held.nullCounts].sort((a, b) => a - b);
    const { nullCounts: _, nullRatios, nullDiscrete, nullRatioAt, highRatios: __, ...rest } = held;
    const topNulls = nullRatios
        .map((ratio, run) => ({ run, ratio, at: nullRatioAt[run] }))
        .sort((a, b) => b.ratio - a.ratio)
        .slice(0, 5);
    const ratios = [...nullRatios].sort((a, b) => a - b);
    return {
        ...rest,
        nullRuns: NULL_RUNS,
        topNulls,
        nullCountQuantiles: {
            min: sorted[0],
            median: sorted[sorted.length >> 1],
            p99: sorted[Math.floor(0.99 * (sorted.length - 1))],
            max: sorted[sorted.length - 1],
        },
        nullCountHistogram: Object.fromEntries(
            [...new Set(sorted)].map((c) => [c, sorted.filter((x) => x === c).length]),
        ),
        nullRatioQuantiles: {
            min: ratios[0],
            median: ratios[ratios.length >> 1],
            p99: ratios[Math.floor(0.99 * (ratios.length - 1))],
            max: ratios[ratios.length - 1],
        },
        nullDiscreteRuns: nullDiscrete.filter((d) => d > 0).length,
        aboveFloorFraction: held.aboveValues / held.values,
    };
};

async function device() {
    const app = await openGpuApp({
        defaults: false,
        plugins: [{ name: "step oracle test", gpu: {} }],
    });
    return { app, device: app.world.gpu.device };
}

test("cartpole: every world at every step of the forced schedule equals upstream's step from the port's state", async () => {
    const { app, device: gpu } = await device();
    const batch = new CartpoleBatch(gpu, WORLDS);
    try {
        const held = await hold(
            cartpoleRows(),
            cartpoleScene(),
            batch,
            schedule(60, 600),
            (step, w) => (step <= 150 ? 10 : -10) * (w % 2 === 0 ? 1 : -1),
            undefined,
            undefined,
            undefined,
            LOCALIZED,
        );
        console.log(
            JSON.stringify({
                scene: "cartpole",
                steps: schedule(60, 600),
                worlds: WORLDS,
                ...summary(held),
                adapter: app.world.gpu.adapter,
            }),
        );
        expect(held.consistent).toBe(true);
    } finally {
        batch.dispose();
        app.dispose();
    }
});

test("ragdoll: every world at every step of the fall equals upstream's step from the port's state", async () => {
    const { app, device: gpu } = await device();
    const batch = new RagdollBatch(gpu, WORLDS);
    try {
        const held = await hold(
            ragdollRows(),
            ragdollScene(),
            batch,
            schedule(30, 180),
            () => 0,
            undefined,
            undefined,
            undefined,
            LOCALIZED,
        );
        console.log(
            JSON.stringify({
                scene: "ragdoll",
                steps: schedule(30, 180),
                worlds: WORLDS,
                ...summary(held),
                adapter: app.world.gpu.adapter,
            }),
        );
        expect(held.consistent).toBe(true);
    } finally {
        batch.dispose();
        app.dispose();
    }
});

/** Full-scale torques held 20 steps then reversed, every motor together on even worlds and in
 * alternating phases on odd ones, as the whole-rollout smoke test drives them. */
const humanoidActions = (step: number, world: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((step - 1) / 20) + (world % 2 === 0 ? 0 : 3 + m)) % 2 === 0 ? 1 : -1,
    );

async function holdHumanoid(steps: number) {
    const { app, device: gpu } = await device();
    const batch = new HumanoidBatch(gpu, WORLDS);
    const rows = humanoidRows();
    const model = humanoidModel();
    // Each joint's extremes over the port's held run, per world: revolute angle, cone, twist.
    const reached = Array.from({ length: WORLDS }, () =>
        model.joints.map(() => ({ low: Infinity, high: -Infinity, cone: 0 })),
    );
    let lowest = Infinity;
    const touched = new Set<string>();
    try {
        const held = await hold(
            rows,
            humanoidScene(),
            batch,
            steps,
            () => 0,
            (_, after) => {
                const bodies = new Float32Array(after.bodies.buffer);
                for (let w = 0; w < WORLDS; w++) {
                    const q = (b: number) => {
                        const o = (w * rows.bodyCount + b) * BODY_FLOATS + 4;
                        return Array.from(bodies.subarray(o, o + 4));
                    };
                    model.joints.forEach((joint, j) => {
                        const rel = qmul(
                            conjugate(qmul(q(joint.a), joint.frameA)),
                            qmul(q(joint.b), joint.frameB),
                        );
                        const r = reached[w][j];
                        r.low = Math.min(r.low, twistAngle(rel));
                        r.high = Math.max(r.high, twistAngle(rel));
                        r.cone = Math.max(r.cone, swingAngle(rel));
                    });
                    for (let b = 1; b < rows.bodyCount; b++)
                        lowest = Math.min(
                            lowest,
                            bodies[(w * rows.bodyCount + b) * BODY_FLOATS + 1],
                        );
                    const contacts = after.contacts;
                    const per = contacts.length / WORLDS;
                    for (let o = w * per; o < (w + 1) * per; o += CONTACT_FLOATS)
                        if (contacts[o + 3])
                            touched.add(
                                [contacts[o + 4], contacts[o + 5]]
                                    .map((shape) => model.shapes[shape].kind)
                                    .join("/"),
                            );
                }
            },
            (step) => {
                gpu.queue.writeBuffer(
                    batch.actions,
                    0,
                    Float32Array.from(
                        { length: WORLDS * ACTION_COUNT },
                        (_, i) =>
                            humanoidActions(step, Math.floor(i / ACTION_COUNT))[i % ACTION_COUNT],
                    ),
                );
                const encoder = gpu.createCommandEncoder();
                batch.encodeActions(encoder);
                gpu.queue.submit([encoder.finish()]);
            },
            undefined,
            LOCALIZED,
        );
        // Degrees short of each limit, negative once past it; a lock's band is the default pose's
        // twist ±1 degree, from its spring target.
        const deg = (x: number) => (x * 180) / Math.PI;
        const shortfall = reached.map((joints) =>
            joints.map((r, j) => {
                const joint = model.joints[j];
                if (joint.kind === "revolute")
                    return [deg(r.low - joint.lower), deg(joint.upper - r.high)];
                const locked = parts[joint.b - 1].hinges.length === 2;
                const rest = twistAngle(joint.target);
                const [lower, upper] = locked
                    ? [rest - Math.PI / 180, rest + Math.PI / 180]
                    : [joint.lower, joint.upper];
                return [deg(joint.cone - r.cone), deg(r.low - lower), deg(upper - r.high)];
            }),
        );
        // The full schedule drives every joint past its limits and every pair kind into contact.
        if (steps === 1500) {
            for (const joints of shortfall)
                for (const s of joints.flat()) expect(s).toBeLessThanOrEqual(0);
            expect([...touched].sort()).toEqual(["0/0", "0/1", "1/1", "2/0", "2/1"]);
            expect(lowest).toBeLessThan(0.1);
        }
        console.log(
            JSON.stringify({
                scene: "humanoid",
                steps,
                worlds: WORLDS,
                ...summary(held),
                pairKinds: [...touched].sort(),
                shortfall: shortfall.map((w) => w.map((s) => s.map(Math.round))),
                adapter: app.world.gpu.adapter,
            }),
        );
        expect(held.consistent).toBe(true);
    } finally {
        batch.dispose();
        app.dispose();
    }
}

test(`humanoid: every world at every step of ${schedule(30, 1500)} torque-driven steps equals upstream's step from the port's state`, () =>
    holdHumanoid(schedule(30, 1500)));

// The expected-error test: each perturbed port stage, and a gross readback error where a world may be
// excluded, must fail the scene's consistency test over its schedule, its count above the threshold
// its own null runs set, not only exceed one quantity.
const perturbations: [string, string, string, string][] = [
    [
        "joint warm start's linear impulse scaled by 0.99",
        "solver",
        "        p = j.linear.xyz;",
        "        p = 0.99*j.linear.xyz;",
    ],
    [
        "contact friction cap scaled by 0.99",
        "contacts",
        "let cap=friction*total;",
        "let cap=0.99*friction*total;",
    ],
    [
        "ground contacts' friction cap scaled by 0.99",
        "contacts",
        "let cap=friction*total;",
        "let cap=select(1.0,0.99,a.mass.x==0.0)*friction*total;",
    ],
];
// Every probe runs in bun run test too, over a 45-step schedule, which the ground contacts' friction
// cap needs: its first world-step out of bound is step 45.
for (const [name, , from, to] of perturbations) {
    test(`ragdoll: ${name} fails the consistency test`, async () => {
        const { app, device: gpu } = await device();
        const batch = new PhysicsBatch(gpu, WORLDS, ragdollRows(), {
            shader: (code) => {
                if (code.split(from).length !== 2)
                    throw new Error(`perturbation site is not unique: ${from}`);
                return code.replace(from, to);
            },
        });
        try {
            const held = await hold(
                ragdollRows(),
                ragdollScene(),
                batch,
                schedule(45, 180),
                () => 0,
            );
            console.log(JSON.stringify({ perturbation: name, ...probeSummary(held) }));
            expect(held.consistent).toBe(false);
        } finally {
            batch.dispose();
            app.dispose();
        }
    });
}

// At step 5 every world has a segment decision whose other side some randomly rounded runs take, so a
// failing world reaches the exclusion path, which must not forgive a gross error either. (Under the
// perturbed-input spread this probe sat at step 157, where rolling was; under the 299-run spread no
// rolling decision is taken the other way within 160 steps.)
test("ragdoll: 100 m/s on body 10 at step 5, where a world may be excluded, fails the consistency test through the exclusion", async () => {
    const { app, device: gpu } = await device();
    const batch = new RagdollBatch(gpu, WORLDS);
    const rows = ragdollRows();
    try {
        const held = await hold(
            rows,
            ragdollScene(),
            batch,
            schedule(45, 180),
            () => 0,
            (step, after) => {
                if (step !== 5) return;
                const f = new Float32Array(after.bodies.buffer);
                for (let w = 0; w < WORLDS; w++)
                    f[(w * rows.bodyCount + 10) * BODY_FLOATS + 8] += 100;
            },
        );
        console.log(JSON.stringify({ perturbation: "100 m/s at step 5", ...probeSummary(held) }));
        expect(held.consistent).toBe(false);
        expect(held.at.some((at) => at.startsWith("step 5,") && /exclu/.test(at))).toBe(true);
    } finally {
        batch.dispose();
        app.dispose();
    }
});

test("cold, warm and partly warm result caches give bit-equal holds", async () => {
    const holdWith = async (cache: string | undefined) => {
        const { app, device: gpu } = await device();
        const batch = new RagdollBatch(gpu, WORLDS);
        try {
            const held = await hold(
                ragdollRows(),
                ragdollScene(),
                batch,
                6,
                () => 0,
                undefined,
                undefined,
                cache,
            );
            // Wall times, and where a null run's maximum fell (known only when its scores are
            // computed, not read), describe the run, not its verdict.
            const { timing: _, oracleProfile: __, nullRatioAt: ___, ...verdict } = held;
            return verdict;
        } finally {
            batch.dispose();
            app.dispose();
        }
    };
    const cold = mkdtempSync(join(tmpdir(), "step-oracle-results-"));
    const partial = mkdtempSync(join(tmpdir(), "step-oracle-results-"));
    try {
        const uncached = await holdWith(undefined);
        expect(await holdWith(cold)).toEqual(uncached);
        expect(await holdWith(cold)).toEqual(uncached);
        // Partly warm: every other spread and null score kept.
        for (const kind of ["spreads", "null-scores"]) {
            const files = readdirSync(join(cold, kind)).sort();
            // Its worlds start alike, so each step is one key.
            expect(files.length).toBe(6);
            mkdirSync(join(partial, kind));
            for (const [n, f] of files.entries())
                if (n % 2 === 0) cpSync(join(cold, kind, f), join(partial, kind, f));
        }
        expect(await holdWith(partial)).toEqual(uncached);
    } finally {
        rmSync(cold, { recursive: true, force: true });
        rmSync(partial, { recursive: true, force: true });
    }
});

test("a stage stop holds the port to upstream within a step", async () => {
    const { app, device: gpu } = await device();
    const batch = new CartpoleBatch(gpu, 1);
    const oracle = await openStepOracle(BOX3D_SHA, cartpoleScene());
    try {
        gpu.queue.writeBuffer(batch.forces, 0, Float32Array.from([10]));
        const before = await batch.rows();
        const state = portState(cartpoleRows(), before, 0, 10, oracle.initial);
        for (const stage of ["velocities", "warm", "solve", "positions", "relax"] as const) {
            gpu.queue.writeBuffer(batch.bodies, 0, before.bodies);
            gpu.queue.writeBuffer(batch.joints, 0, before.joints);
            const encoder = gpu.createCommandEncoder();
            batch.encode(encoder, undefined, { substep: 1, stage });
            gpu.queue.submit([encoder.finish()]);
            const rows = new Float32Array((await batch.rows()).bodies.buffer);
            const upstream = (await oracle.step({ ...state, stop: { substep: 1, stage } })).stage!;
            upstream.bodies.forEach((b, i) => {
                if (!b) return;
                const o = i * BODY_FLOATS;
                const port = [
                    ...rows.subarray(o + 8, o + 11),
                    ...rows.subarray(o + 12, o + 15),
                    ...rows.subarray(o + 16, o + 19),
                ];
                const box3d = [...b.linearVelocity, ...b.angularVelocity, ...b.deltaPosition];
                for (let k = 0; k < box3d.length; k++)
                    expect(
                        Math.abs(port[k] - box3d[k]) / Math.max(1, Math.abs(box3d[k])),
                    ).toBeLessThanOrEqual(FLOOR);
            });
        }
    } finally {
        oracle.close();
        batch.dispose();
        app.dispose();
    }
});
