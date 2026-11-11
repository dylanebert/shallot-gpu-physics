import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import {
    type Entity,
    entityOf,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
} from "box3d-oracle/bin/step.ts";
import { type BatchRows, CartpoleBatch, RagdollBatch } from "../src";
import { cartpoleRows } from "../src/cartpole";
import { ragdollRows } from "../src/ragdoll";
import { BODY_FLOATS, type SceneRows } from "../src/scene";
import {
    BOX3D_SHA,
    cartpoleScene,
    compare,
    compareMass,
    type Derived,
    type Errors,
    FLOOR,
    openStepOracle,
    portState,
    ragdollScene,
} from "./step-oracle";

// Building the step lane fetches official Box3D once into box3d-oracle's cache.
setDefaultTimeout(600_000);

const WORLDS = 4;

/** Upstream's result the port's world matches within tolerance, or why none does. A world whose
 * step upstream reports an ill-conditioned decision for may match upstream with that decision's
 * other side instead (box3d-oracle's step lane, `illConditioned`). */
/** Upstream's result the port's world matches within tolerance, or why none does. A world whose
 * step upstream reports an ill-conditioned decision for may match upstream with that decision's
 * other side instead (box3d-oracle's step lane, `illConditioned`). Each candidate carries its spread. */
async function match(
    rows: SceneRows,
    after: BatchRows,
    world: number,
    state: StepState,
    oracle: StepOracle,
): Promise<
    | { result: StepResult; errors: Errors; derived: Derived; flipped: boolean; reported: string[] }
    | string
> {
    const check = (candidate: { result: StepResult; spread: Map<string, number> }) => {
        const errors: Errors = {};
        const derived: Derived = { above: false, ratio: 1, where: "" };
        try {
            compare(rows, after, world, candidate.result, errors, candidate.spread, derived);
        } catch (error) {
            return (error as Error).message;
        }
        for (const [name, error] of Object.entries(errors))
            if (!(error <= 1)) return `${name} is ${error} times its tolerance`;
        return { errors, derived };
    };
    const first = await oracle.stepWithSpread(state);
    const reported = [...new Set(first.result.illConditioned.map((d) => d.kind))];
    const direct = check(first);
    if (typeof direct !== "string")
        return { result: first.result, ...direct, flipped: false, reported };
    const keys = [...new Set(first.result.illConditioned.map((d) => JSON.stringify(entityOf(d))))];
    const entities: Entity[] = keys.map((key) => JSON.parse(key));
    for (const flip of [...entities.map((e) => [e]), ...(entities.length > 1 ? [entities] : [])]) {
        const other = await oracle.stepWithSpread({ ...state, flip });
        const checked = check(other);
        if (typeof checked !== "string")
            return { result: other.result, ...checked, flipped: true, reported };
    }
    return direct;
}

interface Held {
    /** Each quantity's largest error over its tolerance. */
    errors: Errors;
    /** World-steps with an ill-conditioned decision, per branch. */
    reported: Record<string, number>;
    otherSide: number;
    /** World-steps whose derived tolerance exceeded the floor somewhere, and the largest ratio. */
    aboveFloor: number;
    maxRatio: number;
    where: string;
}

async function hold(
    rows: SceneRows,
    scene: StepScene,
    batch: CartpoleBatch | RagdollBatch,
    steps: number,
    force: (step: number, world: number) => number,
): Promise<Held> {
    const oracle = await openStepOracle(BOX3D_SHA, scene);
    const held: Held = {
        errors: {},
        reported: {},
        otherSide: 0,
        aboveFloor: 0,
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
            const before = await batch.rows();
            const states = forces.map((f, w) => portState(rows, before, w, f, previous[w]));
            batch.step();
            const after = await batch.rows();
            for (let w = 0; w < WORLDS; w++) {
                const matched = await match(rows, after, w, states[w], oracle);
                if (typeof matched === "string")
                    throw new Error(`step ${step}, world ${w}: ${matched}`);
                for (const kind of matched.reported)
                    held.reported[kind] = (held.reported[kind] ?? 0) + 1;
                if (matched.flipped) held.otherSide++;
                if (matched.derived.above) held.aboveFloor++;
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
            600,
            (step, w) => (step <= 150 ? 10 : -10) * (w % 2 === 0 ? 1 : -1),
        );
        console.log(
            JSON.stringify({
                scene: "cartpole",
                steps: 600,
                worlds: WORLDS,
                ...held,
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
        const held = await hold(ragdollRows(), ragdollScene(), batch, 180, () => 0);
        console.log(
            JSON.stringify({
                scene: "ragdoll",
                steps: 180,
                worlds: WORLDS,
                ...held,
                adapter: app.world.gpu.adapter,
            }),
        );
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
