import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { CudaCartpoleBatch, CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { applyOp3Targets, OP3_HOME, Op3Plugin, op3Model, spawnOp3 } from "../src/op3";
import { BODY_FLOATS, readPose } from "../src/scene";
import { registerOp3Stand } from "./op3-stand";

const STEPS = 1000;

test.skipIf(!cudaAvailable())(
    "cuda: OP3 uses Box3D's float32 step timing",
    () => {
        const batch = new CudaOp3Batch(1);
        try {
            const dt = Math.fround(1 / 60);
            const invH = Math.fround(16 * Math.fround(1 / dt));
            expect(batch.stepTiming()).toEqual({
                h: Math.fround(dt / 16),
                jointHertz: Math.min(240, Math.fround(0.25 * invH)),
                contactHertz: Math.min(30, Math.fround(0.125 * invH)),
            });
        } finally {
            batch.dispose();
        }
    },
    TIMEOUT.gpu,
);

test.skipIf(!cudaAvailable())(
    "cuda: an OP3 step does not change a live cartpole batch",
    () => {
        const control = new CudaCartpoleBatch(1);
        const probe = new CudaCartpoleBatch(1);
        try {
            control.setForces(Float32Array.of(1));
            probe.setForces(Float32Array.of(1));
            control.step();
            const op3 = new CudaOp3Batch(1);
            try {
                op3.step();
                probe.step();
                expect(probe.rows()).toEqual(control.rows());
            } finally {
                op3.dispose();
            }
        } finally {
            probe.dispose();
            control.dispose();
        }
    },
    TIMEOUT.gpu,
);

test.skipIf(!cudaAvailable())(
    "OP3 standing trunk sag on standard physics and CUDA",
    async () => {
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [Op3Plugin],
            setup(world) {
                entities = spawnOp3(world);
            },
        });
        const { world } = app;
        const batch = new CudaOp3Batch(1);
        const y = world.storage(Transform).translation.y;
        const homeY = op3Model(1)[0].position[1];
        let standardSag = 0;
        let cudaSag = 0;
        try {
            for (let step = 0; step < STEPS; step++) {
                applyOp3Targets(world, entities, OP3_HOME);
                world.tick();
                batch.applyTargets();
                batch.step();
                const bodies = new Float32Array(batch.rows().bodies.buffer);
                standardSag = Math.max(standardSag, homeY - y.get(entities[1]));
                cudaSag = Math.max(cudaSag, homeY - readPose(bodies, BODY_FLOATS).position[1]);
            }
            console.log(`OP3 standing sag: standard ${standardSag} m, CUDA ${cudaSag} m`);
            const maxSag = 0.008;
            expect({ standard: standardSag < maxSag, cuda: cudaSag < maxSag }).toEqual({
                standard: true,
                cuda: true,
            });
        } finally {
            batch.dispose();
            await app.dispose();
        }
    },
    TIMEOUT.gpu,
);

registerOp3Stand(1, 1);
registerOp3Stand(1, 1.83);
