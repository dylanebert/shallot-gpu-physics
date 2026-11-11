import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import type { StepResult, StepScene } from "box3d-oracle/bin/step.ts";
import { CartpoleBatch, RagdollBatch } from "../src";
import { cartpoleRows } from "../src/cartpole";
import { ragdollRows } from "../src/ragdoll";
import type { SceneRows } from "../src/scene";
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
// Relative to the larger of one and Box3D's magnitude. The port's float noise from a shared state
// is at most 2e-5 (the ragdoll's joint impulses before ground contact); MuJoCo Warp asserts 5e-4.
const TOLERANCE = 1e-4;

async function hold(
    rows: SceneRows,
    scene: StepScene,
    batch: CartpoleBatch | RagdollBatch,
    steps: number,
    force: (step: number, world: number) => number,
): Promise<Errors> {
    const oracle = await openStepOracle(BOX3D_SHA, scene);
    const errors: Errors = {};
    try {
        compareMass(rows, oracle, errors);
        expect(errors["body mass"]).toBeLessThanOrEqual(TOLERANCE);
        let fat = Array.from({ length: WORLDS }, () => oracle.initial.fatAabbs);
        for (let step = 1; step <= steps; step++) {
            const forces = Array.from({ length: WORLDS }, (_, w) => force(step, w));
            if (batch instanceof CartpoleBatch)
                batch.device.queue.writeBuffer(batch.forces, 0, Float32Array.from(forces));
            const before = await batch.rows();
            const results: Promise<StepResult>[] = [];
            for (let w = 0; w < WORLDS; w++)
                results.push(oracle.step(portState(rows, before, w, forces[w], fat[w])));
            batch.step();
            const after = await batch.rows();
            const upstream = await Promise.all(results);
            for (let w = 0; w < WORLDS; w++) {
                const stepErrors: Errors = {};
                try {
                    compare(rows, after, w, upstream[w], stepErrors);
                } catch (error) {
                    throw new Error(`step ${step}, world ${w}: ${(error as Error).message}`);
                }
                for (const [name, error] of Object.entries(stepErrors)) {
                    if (!(error <= TOLERANCE))
                        throw new Error(`step ${step}, world ${w}: ${name} differs by ${error}`);
                    errors[name] = Math.max(errors[name] ?? 0, error);
                }
            }
            fat = upstream.map((r) => r.fatAabbs);
        }
    } finally {
        oracle.close();
    }
    return errors;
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
        const errors = await hold(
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
                errors,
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
        const errors = await hold(ragdollRows(), ragdollScene(), batch, 180, () => 0);
        console.log(
            JSON.stringify({
                scene: "ragdoll",
                steps: 180,
                worlds: WORLDS,
                errors,
                adapter: app.world.gpu.adapter,
            }),
        );
    } finally {
        batch.dispose();
        app.dispose();
    }
});
