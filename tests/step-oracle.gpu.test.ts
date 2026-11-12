import { expect, setDefaultTimeout, test } from "bun:test";
import { cpSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { availableParallelism, tmpdir } from "node:os";
import { join } from "node:path";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import {
    buildStepOracle,
    buildStepOracleVfc,
    oracleCacheDirectory,
} from "box3d-oracle/bin/oracle.ts";
import {
    encodeState,
    familyQuantile,
    type StepResult,
    type StepScene,
    type StepState,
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
    compareMass,
    type Errors,
    FLOOR,
    humanoidScene,
    openStepOracle,
    portResult,
    portState,
    quantitiesPerStep,
    ragdollScene,
    type WorldMeta,
} from "./step-oracle";
import {
    fromWire,
    type Localized,
    type LocalizedCandidate,
    largest,
    NULL_RUNS,
    toWire,
    type WorldStepScore,
    type WorldStepTask,
} from "./step-oracle-world";

// Three tiers. bun run test draws no randomly rounded run: here only the stage stop's native hold runs.
// bun run qualify-oracle --short (QUALIFY_ORACLE=short) holds each scene over a short schedule with
// every probe, the loop's check; bun run qualify-oracle (QUALIFY_ORACLE=full) over its full schedule,
// with localized sensitivity, its printed JSON recorded in the commit that changes the port, the oracle
// or the statistics. Each schedule has its own N and k and its own null runs: the scenes are judged by
// an ensemble consistency test (step-oracle-world.ts), since box3d-oracle's bounds guarantee per
// quantity, not over a schedule. Building the step lane fetches official Box3D once into
// box3d-oracle's cache; the runs need a native Verificarlo, here or on the judge's host
// (STEP_ORACLE_JUDGE).
const TIER = process.env.QUALIFY_ORACLE;
const QUALIFY = TIER === "full";
/** A test that draws randomly rounded runs, skipped, by name, outside qualify-oracle. */
const stochastic = test.skipIf(TIER !== "short" && TIER !== "full");
/** qualify-oracle's scene holds also measure localized sensitivity (step-oracle-world.ts). */
const LOCALIZED = QUALIFY || process.env.STEP_ORACLE_LOCALIZED === "1";
const schedule = (short: number, full: number) => (QUALIFY ? full : short);
setDefaultTimeout(QUALIFY ? 14_400_000 : 600_000);

const WORLDS = 4;

/** The excluded share of a scene's world-steps above which the oracle is too weak there, fixed with
 * the rule: past it the hold stops rather than widening anything. */
const EXCLUSION_GUARD = 0.01;

/** bun run test's result cache, under box3d-oracle's: spreads/ and null-scores/. qualify-oracle keeps
 * none: it computes each distinct world-step once within a hold, and stays cold. */
const RESULTS = join(oracleCacheDirectory(), "step-oracle-results");

interface Held {
    /** Each quantity's largest error over its tolerance. */
    errors: Errors;
    /** World-steps with an ill-conditioned decision, per branch, and those excluded, per branch. */
    reported: Record<string, number>;
    excluded: Record<string, number>;
    excludedSteps: number;
    otherSide: number;
    /** World-steps whose chosen flipped step changed a contact cache the next state read; the hold
     * records states from the direct step, so any fails it. */
    cacheDivergent: number;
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
     * building the step lane's states, the native lane's step for each next state's caches, the
     * judging's wall time, and, summed over workers, the stochastic runs (a spread's 299 and the 598
     * null runs, with their encoding, decoding and bounds) and scoring; and the oracle's own split of
     * the stochastic part summed over workers (box3d-oracle's stepProfile). */
    timing: {
        port: number;
        readback: number;
        state: number;
        native: number;
        judged: number;
        stochastic: number;
        scoring: number;
    };
    /** Distinct world-steps judged. */
    distinct: number;
    oracleProfile: Record<string, number>;
    /** Where each null run's largest ratio occurred, with its bound model and comparison path. */
    nullRatioAt: string[];
    /** The port's two largest world-step ratios, to judge a localized probe at one world-step. */
    topRatios: { step: number; world: number; ratio: number }[];
    /** Localized sensitivity, measured, not gated (step-oracle-world.ts's localized candidates). */
    localized: Localized[];
    consistent: boolean;
    maxRatio: number;
    where: string;
}

/** Holds the port to upstream over a schedule. The port runs it first on the GPU, the native lane
 * stepping upstream from each of its states to carry the next state's contact caches; then every
 * distinct world-step (a scene's worlds that share actions share states) is judged once, fanned out
 * across worker threads each with its own oracle and lane; then the scores are summed in step order. */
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
    /** The result cache's directory: bun run test's; none in qualify-oracle. */
    cache: string | undefined = QUALIFY ? undefined : RESULTS,
    /** Measure localized sensitivity in world 0 (qualify-oracle's scene holds). */
    localized = false,
): Promise<Held> {
    const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
    const held: Held = {
        errors: {},
        reported: {},
        excluded: {},
        excludedSteps: 0,
        otherSide: 0,
        cacheDivergent: 0,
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
        timing: { port: 0, readback: 0, state: 0, native: 0, judged: 0, stochastic: 0, scoring: 0 },
        oracleProfile: {},
        distinct: 0,
        topRatios: [],
        localized: [],
        consistent: false,
        maxRatio: 1,
        where: "",
    };
    const recorded: {
        step: number;
        world: number;
        state: StepState;
        meta: WorldMeta;
        port: StepResult;
    }[] = [];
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
                const { meta, result: port } = portResult(rows, after, w);
                recorded.push({ step, world: w, state: states[w], meta, port });
                previous[w] = await oracle.step(states[w]);
            }
            lap("native");
        }
    } finally {
        oracle.close();
    }
    // Judge each distinct state once, in parallel, every world's port from it scored against it.
    const started = performance.now();
    const keyOf = (r: (typeof recorded)[number]) =>
        JSON.stringify([encodeState(scene, r.state), r.meta]);
    const groups = new Map<string, WorldStepTask>();
    const where = recorded.map((r) => {
        const key = keyOf(r);
        let task = groups.get(key);
        if (!task)
            groups.set(
                key,
                (task = {
                    step: r.step,
                    world: r.world,
                    state: r.state,
                    meta: r.meta,
                    ports: [],
                    k: held.k,
                    localized: false,
                }),
            );
        if (localized && r.world === 0 && task.ports.length > 0)
            throw new Error("world 0's port is not its state's first");
        if (localized && r.world === 0) task.localized = true;
        task.ports.push(r.port);
        return { task, port: task.ports.length - 1 };
    });
    const firstOf = [...groups.values()];
    held.distinct = firstOf.length;
    const judged = await judgeAll(scene, firstOf, cache);
    const scores = new Map(firstOf.map((t, n) => [t, judged[n]]));
    held.timing.judged = performance.now() - started;
    for (const s of judged) {
        held.timing.stochastic += s.time.stochastic;
        held.timing.scoring += s.time.scoring;
        for (const [key, v] of Object.entries(s.profile))
            held.oracleProfile[key] = (held.oracleProfile[key] ?? 0) + v;
    }
    const candidates: (LocalizedCandidate & { step: number; cleanExceed: number })[] = [];
    recorded.forEach((r, n) => {
        const { step, world: w } = r;
        const judged = scores.get(where[n].task)!;
        // A state's null runs count once per world that reached it, as each world's port is held.
        judged.nulls.forEach((score, j) => {
            if (score === null) held.nullDiscrete[j]++;
            else {
                held.nullCounts[j] += score[0];
                if (score[1] > held.nullRatios[j]) {
                    held.nullRatios[j] = score[1];
                    held.nullRatioAt[j] = judged.nullAt[j]
                        ? `step ${step}, world ${w}, ${judged.nullAt[j]}`
                        : "";
                }
            }
        });
        const scored = judged.scored[where[n].port];
        if (typeof scored === "string") {
            held.discrete++;
            if (held.at.length < 20) held.at.push(`step ${step}, world ${w}: ${scored}`);
            return;
        }
        if (judged.cacheDiverges[where[n].port]) held.cacheDivergent++;
        held.count += scored.exceed;
        held.topRatios.push({ step, world: w, ratio: largest(scored.errors) });
        held.topRatios.sort((x, y) => y.ratio - x.ratio);
        held.topRatios.length = Math.min(2, held.topRatios.length);
        if (w === 0)
            for (const c of judged.candidates)
                candidates.push({ ...c, step, cleanExceed: scored.exceed });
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
        for (const kind of scored.unstable) held.reported[kind] = (held.reported[kind] ?? 0) + 1;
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
    });
    held.threshold = Math.max(...held.nullCounts);
    held.ratioThreshold = Math.max(...held.nullRatios);
    // The localized probes: per place, the world-step whose tolerance most exceeds the floor, and the
    // first on the floor from the schedule's middle. A probe changes one comparison and no state (it
    // edits the readback, not the GPU rows), so its schedule's thresholds are this hold's.
    for (const place of new Set(candidates.map((c) => c.place))) {
        const of = candidates.filter((c) => c.place === place);
        const high = of
            .filter((c) => c.kind === "high")
            .reduce<(typeof of)[number] | undefined>(
                (a, c) => (!a || c.ratio > a.ratio ? c : a),
                undefined,
            );
        const floor = of.find((c) => c.kind === "floor" && c.step >= Math.ceil(steps / 2));
        for (const c of [high, floor]) {
            if (!c) continue;
            const { ratio: _, ...probe } = c;
            held.localized.push({
                ...probe,
                multiples: probe.multiples.map((m) => {
                    const count = held.count - probe.cleanExceed + m.exceed;
                    const elsewhere =
                        held.topRatios.find((t) => t.step !== probe.step || t.world !== 0)?.ratio ??
                        0;
                    const largestRatio = Math.max(elsewhere, m.ratio);
                    return {
                        ...m,
                        count,
                        largest: largestRatio,
                        caughtBy:
                            [
                                count > held.threshold ? "count" : "",
                                largestRatio > held.ratioThreshold ? "ratio" : "",
                            ]
                                .filter(Boolean)
                                .join("+") || "missed",
                    };
                }),
            });
        }
    }
    // The exclusion guard, fixed with the rule, still bounds how much of a scene may be excluded.
    held.consistent =
        held.discrete === 0 &&
        held.cacheDivergent === 0 &&
        held.count <= held.threshold &&
        held.ratio <= held.ratioThreshold &&
        held.excludedSteps <= EXCLUSION_GUARD * steps * WORLDS;
    return held;
}

/** Judges tasks across one worker thread per core, each with its own oracle and one lane: here, or,
 * when STEP_ORACLE_JUDGE names a shell command that runs step-oracle-judge.ts (on a lane host, over
 * ssh), there, so the port's host keeps its cores. A cache path is the judge host's. */
async function judgeAll(
    scene: StepScene,
    tasks: WorldStepTask[],
    cache?: string,
): Promise<WorldStepScore[]> {
    const remote = process.env.STEP_ORACLE_JUDGE;
    if (remote) {
        const judge = Bun.spawn(["sh", "-c", remote], {
            stdin: "pipe",
            stdout: "pipe",
            stderr: "inherit",
        });
        judge.stdin.write(`${toWire({ scene, cache })}\n`);
        for (const [id, task] of tasks.entries()) judge.stdin.write(`${toWire({ id, task })}\n`);
        judge.stdin.end();
        const scores: WorldStepScore[] = new Array(tasks.length);
        let buffered = "";
        let received = 0;
        const decoder = new TextDecoder();
        for await (const chunk of judge.stdout) {
            buffered += decoder.decode(chunk, { stream: true });
            const lines = buffered.split("\n");
            buffered = lines.pop()!;
            for (const line of lines) {
                const message = fromWire(line) as {
                    id: number;
                    score?: WorldStepScore;
                    error?: string;
                };
                if (message.error) throw new Error(message.error);
                scores[message.id] = message.score!;
                received++;
            }
        }
        if ((await judge.exited) !== 0 || received !== tasks.length)
            throw new Error(
                `the judge returned ${received} of ${tasks.length} scores (exit ${judge.exitCode})`,
            );
        return scores;
    }
    // Both builds once, here, before the workers that use them start.
    buildStepOracle(BOX3D_SHA);
    buildStepOracleVfc(BOX3D_SHA);
    const count = Math.min(availableParallelism(), tasks.length);
    const workers = Array.from(
        { length: count },
        () => new Worker(new URL("./step-oracle.worker.ts", import.meta.url).href),
    );
    const scores: WorldStepScore[] = new Array(tasks.length);
    let next = 0;
    try {
        await Promise.all(
            workers.map(async (worker) => {
                for (let n = next++; n < tasks.length; n = next++) {
                    scores[n] = await new Promise<WorldStepScore>((resolve, reject) => {
                        worker.onmessage = (event: MessageEvent) =>
                            event.data.error
                                ? reject(new Error(event.data.error))
                                : resolve(event.data.score);
                        worker.postMessage({ id: n, scene, cache, lanes: 1, task: tasks[n] });
                    });
                }
            }),
        );
    } finally {
        for (const worker of workers) worker.postMessage({});
    }
    return scores;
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
    const { nullCounts: _, nullRatios, nullDiscrete, nullRatioAt, ...rest } = held;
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

stochastic(
    "cartpole: every world at every step of the forced schedule equals upstream's step from the port's state",
    async () => {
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
    },
);

stochastic(
    "ragdoll: every world at every step of the fall equals upstream's step from the port's state",
    async () => {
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
    },
);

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

stochastic(
    `humanoid: every world at every step of ${schedule(30, 1500)} torque-driven steps equals upstream's step from the port's state`,
    () => holdHumanoid(schedule(30, 1500)),
);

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
    stochastic(`ragdoll: ${name} fails the consistency test`, async () => {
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
stochastic(
    "ragdoll: 100 m/s on body 10 at step 5, where a world may be excluded, fails the consistency test through the exclusion",
    async () => {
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
            console.log(
                JSON.stringify({ perturbation: "100 m/s at step 5", ...probeSummary(held) }),
            );
            expect(held.consistent).toBe(false);
            expect(held.at.some((at) => at.startsWith("step 5,") && /exclu/.test(at))).toBe(true);
        } finally {
            batch.dispose();
            app.dispose();
        }
    },
);

stochastic("cold, warm and partly warm result caches give bit-equal holds", async () => {
    // The cache directories are this host's, so the judge is too, whatever STEP_ORACLE_JUDGE names.
    const remote = process.env.STEP_ORACLE_JUDGE;
    delete process.env.STEP_ORACLE_JUDGE;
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
        if (remote !== undefined) process.env.STEP_ORACLE_JUDGE = remote;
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
