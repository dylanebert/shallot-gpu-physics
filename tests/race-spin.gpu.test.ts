import { expect, test } from "bun:test";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { RACE_STEPS_PER_FRAME } from "../src/race-frame";
import { BODY_FLOATS, BODY_LAYOUT, writeLocalInertia } from "../src/scene";

test.skipIf(!cudaAvailable())(
    "CUDA caps angular displacement per collision pass",
    () => {
        for (const [stepsPerFrame, initial, expected] of [
            [1, 100, 15 * Math.PI],
            [RACE_STEPS_PER_FRAME, 100, 100],
            [RACE_STEPS_PER_FRAME, 300, 60 * Math.PI],
        ]) {
            const bodies = new Float32Array(2 * BODY_FLOATS);
            bodies[BODY_LAYOUT.rotation + 3] = 1;
            const spinner = bodies.subarray(BODY_FLOATS);
            spinner[BODY_LAYOUT.rotation + 3] = 1;
            spinner[BODY_LAYOUT.angularVelocity] = initial;
            spinner[23] = spinner[24] = spinner[40] = spinner[45] = spinner[50] = 1;
            writeLocalInertia(spinner, 0, [1, 0, 0, 1, 0, 1]);
            const batch = new CudaRagdollBatch(1, {
                stepsPerFrame,
                gravity: [0, 0, 0],
                bodyCount: 2,
                jointCount: 0,
                colors: [],
                bodies,
                joints: new Float32Array(),
                contacts: new Uint32Array(),
                shapes: new Float32Array(),
                contactColors: [],
            });
            try {
                batch.step({ substep: 0, stage: "positions" });
                const angular = new Float32Array(batch.bodyRows().buffer)[
                    BODY_FLOATS + BODY_LAYOUT.angularVelocity
                ];
                expect(Math.abs(angular - expected)).toBeLessThan(1e-4);
            } finally {
                batch.dispose();
            }
        }
    },
    5000,
);
