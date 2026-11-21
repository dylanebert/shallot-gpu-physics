import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import {
    applyBerkeleyHumanoidTargets,
    BERKELEY_HOME,
    BerkeleyHumanoidPlugin,
    berkeleyModel,
    spawnBerkeleyHumanoid,
} from "../src/berkeley";
import { CudaBerkeleyHumanoidBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose } from "../src/scene";

// Measure initial load sag before the unbalanced home-target pose tips over.
const STEPS = 20;

test.skipIf(!cudaAvailable())(
    "cuda: Berkeley uses Box3D's float32 step timing",
    () => {
        const batch = new CudaBerkeleyHumanoidBatch(1);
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
    "Berkeley initial standing trunk sag on standard physics and CUDA",
    async () => {
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [BerkeleyHumanoidPlugin],
            setup(world) {
                entities = spawnBerkeleyHumanoid(world);
            },
        });
        const { world } = app;
        const batch = new CudaBerkeleyHumanoidBatch(1);
        const y = world.storage(Transform).translation.y;
        const homeY = berkeleyModel()[0].position[1];
        let standardSag = 0;
        let cudaSag = 0;
        try {
            for (let step = 0; step < STEPS; step++) {
                applyBerkeleyHumanoidTargets(world, entities, BERKELEY_HOME);
                world.tick();
                batch.applyTargets();
                batch.step();
                const bodies = new Float32Array(batch.rows().bodies.buffer);
                standardSag = Math.max(standardSag, homeY - y.get(entities[1]));
                cudaSag = Math.max(cudaSag, homeY - readPose(bodies, BODY_FLOATS).position[1]);
            }
            console.log(`Berkeley standing sag: standard ${standardSag} m, CUDA ${cudaSag} m`);
            const maxSag = 0.03;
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
