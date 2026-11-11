import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import {
    entityOf,
    familyQuantile,
    type Spread,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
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
} from "./step-oracle";

// `bun run test` holds each scene over a short schedule; `bun run qualify-oracle` (QUALIFY_ORACLE=1)
// over its full one with every probe, about an hour under the 299-run spread, its printed JSON
// recorded in the commit that changes the port, the oracle or the statistics. Each schedule has its
// own N and k. qualify-oracle also runs the null run: at every world-step an independent randomly
// rounded step (box3d-oracle's independentRun, seeded outside the bounds' runs) is held in the port's
// place, and its reds, false reds on rounding alone, are counted, not failed: box3d-oracle's bounds
// guarantee per quantity, not over a schedule, so this measures what they cannot promise. Building the step lane fetches official Box3D once into box3d-oracle's cache.
const QUALIFY = process.env.QUALIFY_ORACLE === "1";
const schedule = (short: number, full: number) => (QUALIFY ? full : short);
setDefaultTimeout(QUALIFY ? 7_200_000 : 600_000);

const WORLDS = 4;

/** The excluded share of a scene's world-steps above which the oracle is too weak there, fixed with
 * the rule: past it the hold stops rather than widening anything. */
const EXCLUSION_GUARD = 0.01;

type Matched = {
    unmatched: number;
    result: StepResult;
    errors: Errors;
    derived: Derived;
    flipped: boolean;
    excluded: boolean;
    unstable: string[];
};

/** Upstream's result the port's world matches, or why none does. A decision ill-conditioned at this
 * state (box3d-oracle's `unstable`: its margin's tolerance at k over the randomly rounded runs, or its
 * local bound, reaches its threshold) may match with that entity's other side; if none does alone, the world's
 * continuous values are excluded for this step and its discrete state still held exactly. */
/** A world-step's upstream spreads, the flipped ones computed once on demand and shared between the
 * port and the null run. */
interface Upstream {
    state: StepState;
    first: Spread;
    flipped: (decision: Unstable) => Promise<Spread>;
}

function upstream(oracle: StepOracle, state: StepState, first: Spread, k: number): Upstream {
    const cache = new Map<string, Promise<Spread>>();
    return {
        state,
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

async function match(
    compareTo: (result: StepResult, errors: Errors, spread: Spreads, derived: Derived) => void,
    { first, flipped }: Upstream,
    k: number,
): Promise<Matched | string> {
    const check = (candidate: { result: StepResult; spread: Spreads }) => {
        const errors: Errors = {};
        const derived: Derived = {
            above: false,
            ratio: 1,
            where: "",
            values: 0,
            aboveValues: 0,
            tested: 0,
            rejected: 0,
            aboveTested: 0,
            aboveRejected: 0,
            worst: {},
        };
        try {
            compareTo(candidate.result, errors, candidate.spread, derived);
        } catch (error) {
            return (error as Error).message;
        }
        for (const [name, error] of Object.entries(errors))
            if (!(error <= 1))
                return `${name} is ${error} times its tolerance at ${derived.worst[name]}`;
        return { errors, derived };
    };
    const unstable = [...new Set(first.unstable.map((d) => d.kind))];
    const direct = check({
        result: first.result,
        spread: { bounds: first.kept, k },
    });
    if (typeof direct !== "string")
        return {
            result: first.result,
            ...direct,
            flipped: false,
            excluded: false,
            unstable,
            unmatched: first.unmatched,
        };
    for (const decision of first.unstable) {
        const other = await flipped(decision);
        const checked = check({ result: other.result, spread: { bounds: other.kept, k } });
        if (typeof checked !== "string")
            return {
                result: other.result,
                ...checked,
                flipped: true,
                excluded: false,
                unstable,
                unmatched: first.unmatched,
            };
    }
    // Excluded only where a randomly rounded run took a decision's other side, and then still held to
    // the tolerance over every run, those that changed discretely included.
    const justified = first.unstable.filter((d) => d.otherSideRuns > 0);
    if (justified.length === 0) return direct;
    const bounded = check({
        result: first.result,
        spread: { bounds: first.all(), k },
    });
    if (typeof bounded === "string") return `${direct}; excluded, ${bounded}`;
    return {
        result: first.result,
        ...bounded,
        flipped: false,
        excluded: true,
        unstable: [...new Set(justified.map((d) => d.kind))],
        unmatched: first.unmatched,
    };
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
    /** Compared quantities whose runs normality was tested on and rejected for, falling back to the
     * range bound; the same among those above the floor. */
    tested: number;
    rejected: number;
    aboveTested: number;
    aboveRejected: number;
    /** The schedule's N (quantitiesPerStep times steps and worlds) and its Bonferroni quantile. */
    quantities: number;
    k: number;
    /** The null run's world-steps, reds (the first 20 named), exclusions, flips and largest errors. */
    null: {
        worldSteps: number;
        reds: number;
        at: string[];
        excluded: number;
        flipped: number;
        errors: Errors;
    };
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
    /** Also hold an independent randomly rounded run in the port's place at every world-step. */
    nullRun = false,
): Promise<Held> {
    const oracle = await openStepOracle(BOX3D_SHA, scene);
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
        tested: 0,
        rejected: 0,
        aboveTested: 0,
        aboveRejected: 0,
        quantities: 0,
        k: 0,
        null: { worldSteps: 0, reds: 0, at: [], excluded: 0, flipped: 0, errors: {} },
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
            prepare?.(step);
            const before = await batch.rows();
            const states = forces.map((f, w) => portState(rows, before, w, f, previous[w]));
            if (step === 1) {
                held.quantities = quantitiesPerStep(rows, before) * steps * WORLDS;
                held.k = familyQuantile(held.quantities);
            }
            batch.step();
            const after = await batch.rows();
            tamper?.(step, after);
            for (let w = 0; w < WORLDS; w++) {
                const [first, stand] = await Promise.all([
                    oracle.stepWithSpread(states[w], held.k),
                    nullRun ? oracle.independentRun(states[w]) : undefined,
                ]);
                const up = upstream(oracle, states[w], first, held.k);
                const matched = await match(
                    (result, errors, spread, derived) =>
                        compare(rows, after, w, result, errors, spread, derived),
                    up,
                    held.k,
                );
                // The null run: an independent randomly rounded step standing in for the port, held
                // as the port is. A red here is one the oracle raises on upstream's rounding alone.
                if (stand) {
                    const { meta } = portResult(rows, after, w);
                    const nulled = await match(
                        (result, errors, spread, derived) =>
                            compareResults(meta, stand, result, errors, spread, derived),
                        up,
                        held.k,
                    );
                    held.null.worldSteps++;
                    if (typeof nulled === "string") {
                        held.null.reds++;
                        if (held.null.at.length < 20)
                            held.null.at.push(`step ${step}, world ${w}: ${nulled}`);
                    } else {
                        if (nulled.excluded) held.null.excluded++;
                        if (nulled.flipped) held.null.flipped++;
                        for (const [name, error] of Object.entries(nulled.errors))
                            held.null.errors[name] = Math.max(held.null.errors[name] ?? 0, error);
                    }
                }
                if (typeof matched === "string")
                    throw new Error(`step ${step}, world ${w}: ${matched}`);
                for (const kind of matched.unstable)
                    held.reported[kind] = (held.reported[kind] ?? 0) + 1;
                if (matched.excluded) {
                    held.excludedSteps++;
                    for (const kind of matched.unstable)
                        held.excluded[kind] = (held.excluded[kind] ?? 0) + 1;
                    if (held.excludedSteps > EXCLUSION_GUARD * steps * WORLDS)
                        throw new Error(
                            `${held.excludedSteps} excluded world-steps by step ${step} exceed ${EXCLUSION_GUARD * 100}% of the scene's: the oracle is too weak here`,
                        );
                }
                if (matched.flipped) held.otherSide++;
                held.unmatched += matched.unmatched;
                if (matched.derived.above) held.aboveFloor++;
                held.values += matched.derived.values;
                held.aboveValues += matched.derived.aboveValues;
                held.tested += matched.derived.tested;
                held.rejected += matched.derived.rejected;
                held.aboveTested += matched.derived.aboveTested;
                held.aboveRejected += matched.derived.aboveRejected;
                if (matched.derived.ratio > held.maxRatio) {
                    held.maxRatio = matched.derived.ratio;
                    held.where = `step ${step}, world ${w}, ${matched.derived.where}`;
                }
                for (const [name, error] of Object.entries(matched.errors))
                    held.errors[name] = Math.max(held.errors[name] ?? 0, error);
                previous[w] = matched.result;
            }
        }
    } finally {
        oracle.close();
    }
    return held;
}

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
            QUALIFY,
        );
        console.log(
            JSON.stringify({
                scene: "cartpole",
                steps: schedule(60, 600),
                worlds: WORLDS,
                ...held,
                aboveFloorFraction: held.aboveValues / held.values,
                adapter: app.world.gpu.adapter,
            }),
        );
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
            QUALIFY,
        );
        console.log(
            JSON.stringify({
                scene: "ragdoll",
                steps: schedule(30, 180),
                worlds: WORLDS,
                ...held,
                // The named limit: where upstream's own spread exceeds the floor, a port difference
                // inside it is legitimate and not held tighter.
                aboveFloorFraction: held.aboveValues / held.values,
                adapter: app.world.gpu.adapter,
            }),
        );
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
            QUALIFY,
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
                ...held,
                aboveFloorFraction: held.aboveValues / held.values,
                pairKinds: [...touched].sort(),
                shortfall: shortfall.map((w) => w.map((s) => s.map(Math.round))),
                adapter: app.world.gpu.adapter,
            }),
        );
    } finally {
        batch.dispose();
        app.dispose();
    }
}

test(`humanoid: every world at every step of ${schedule(30, 1500)} torque-driven steps equals upstream's step from the port's state`, () =>
    holdHumanoid(schedule(30, 1500)));

// The derived tolerance and exclusions must not forgive a real port difference: each perturbed port
// stage goes red at the floor, and a gross readback error at an excluded step goes red too.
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
// bun run test keeps the probe that goes red at step 1; qualify-oracle runs every one.
for (const [name, , from, to] of QUALIFY ? perturbations : perturbations.slice(0, 1)) {
    test(`ragdoll: ${name} goes red at the floor`, async () => {
        const { app, device: gpu } = await device();
        const batch = new PhysicsBatch(gpu, WORLDS, ragdollRows(), {
            shader: (code) => {
                if (code.split(from).length !== 2)
                    throw new Error(`perturbation site is not unique: ${from}`);
                return code.replace(from, to);
            },
        });
        try {
            const red = await hold(ragdollRows(), ragdollScene(), batch, 180, () => 0).then(
                () => "",
                (error: Error) => error.message,
            );
            console.log(JSON.stringify({ perturbation: name, red }));
            expect(red).toContain("(floor)");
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
test("ragdoll: 100 m/s on body 10 at step 5, where a world may be excluded, goes red through the exclusion", async () => {
    const { app, device: gpu } = await device();
    const batch = new RagdollBatch(gpu, WORLDS);
    const rows = ragdollRows();
    try {
        const red = await hold(
            rows,
            ragdollScene(),
            batch,
            5,
            () => 0,
            (step, after) => {
                if (step !== 5) return;
                const f = new Float32Array(after.bodies.buffer);
                for (let w = 0; w < WORLDS; w++)
                    f[(w * rows.bodyCount + 10) * BODY_FLOATS + 8] += 100;
            },
        ).then(
            () => "",
            (error: Error) => error.message,
        );
        console.log(JSON.stringify({ perturbation: "100 m/s at step 5", red }));
        expect(red).toContain("step 5,");
        expect(red).toContain("; excluded,");
    } finally {
        batch.dispose();
        app.dispose();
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
