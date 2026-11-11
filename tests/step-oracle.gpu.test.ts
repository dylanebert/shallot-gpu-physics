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
    type Errors,
    openStepOracle,
    portState,
    ragdollScene,
} from "./step-oracle";

// Building the step lane fetches official Box3D once into box3d-oracle's cache.
setDefaultTimeout(600_000);

const WORLDS = 4;
// Relative to the larger of one and Box3D's magnitude. The port's float noise from an exact shared state
// is at most 2e-5 (the ragdoll's joint impulses before ground contact); MuJoCo Warp asserts 5e-4.
const TOLERANCE = 1e-4;

/** Upstream's result the port's world matches within tolerance, or why none does. A world whose
 * step upstream reports an ill-conditioned decision for may match upstream with that decision's
 * other side instead (box3d-oracle's step lane, `illConditioned`). */
async function match(
    rows: SceneRows,
    after: BatchRows,
    world: number,
    state: StepState,
    result: StepResult,
    oracle: StepOracle,
): Promise<{ result: StepResult; errors: Errors; flipped: boolean } | string> {
    const check = (candidate: StepResult) => {
        const errors: Errors = {};
        try {
            compare(rows, after, world, candidate, errors);
        } catch (error) {
            return (error as Error).message;
        }
        for (const [name, error] of Object.entries(errors))
            if (!(error <= TOLERANCE)) return `${name} differs by ${error}`;
        return errors;
    };
    const direct = check(result);
    if (typeof direct !== "string") return { result, errors: direct, flipped: false };
    const keys = [...new Set(result.illConditioned.map((d) => JSON.stringify(entityOf(d))))];
    const entities: Entity[] = keys.map((key) => JSON.parse(key));
    for (const flip of [...entities.map((e) => [e]), ...(entities.length > 1 ? [entities] : [])]) {
        const other = await oracle.step({ ...state, flip });
        const errors = check(other);
        if (typeof errors !== "string") return { result: other, errors, flipped: true };
    }
    return direct;
}

async function hold(
    rows: SceneRows,
    scene: StepScene,
    batch: CartpoleBatch | RagdollBatch,
    steps: number,
    force: (step: number, world: number) => number,
): Promise<{ errors: Errors; reported: Record<string, number>; otherSide: number }> {
    const oracle = await openStepOracle(BOX3D_SHA, scene);
    const errors: Errors = {};
    // World-steps with an ill-conditioned decision, per branch.
    const reported: Record<string, number> = {};
    let otherSide = 0;
    try {
        compareMass(rows, oracle, errors);
        expect(errors["body mass"]).toBeLessThanOrEqual(TOLERANCE);
        const previous = Array.from({ length: WORLDS }, () => oracle.initial);
        for (let step = 1; step <= steps; step++) {
            const forces = Array.from({ length: WORLDS }, (_, w) => force(step, w));
            if (batch instanceof CartpoleBatch)
                batch.device.queue.writeBuffer(batch.forces, 0, Float32Array.from(forces));
            const before = await batch.rows();
            const states = forces.map((f, w) => portState(rows, before, w, f, previous[w]));
            const results = states.map((state) => oracle.step(state));
            batch.step();
            const after = await batch.rows();
            const upstream = await Promise.all(results);
            for (let w = 0; w < WORLDS; w++) {
                for (const kind of new Set(upstream[w].illConditioned.map((d) => d.kind)))
                    reported[kind] = (reported[kind] ?? 0) + 1;
                const matched = await match(rows, after, w, states[w], upstream[w], oracle);
                if (typeof matched === "string")
                    throw new Error(`step ${step}, world ${w}: ${matched}`);
                if (matched.flipped) otherSide++;
                for (const [name, error] of Object.entries(matched.errors))
                    errors[name] = Math.max(errors[name] ?? 0, error);
                previous[w] = matched.result;
            }
        }
    } finally {
        oracle.close();
    }
    return { errors, reported, otherSide };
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
                    ).toBeLessThanOrEqual(TOLERANCE);
            });
        }
    } finally {
        oracle.close();
        batch.dispose();
        app.dispose();
    }
});
