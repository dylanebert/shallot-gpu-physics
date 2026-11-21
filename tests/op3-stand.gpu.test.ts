import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { CONTACT_FLOATS } from "../src/contacts";
import { CudaCartpoleBatch, CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { applyOp3Targets, OP3_HOME, Op3Plugin, op3Model, spawnOp3 } from "../src/op3";
import { BODY_FLOATS, BODY_LAYOUT, readPose, rotate } from "../src/scene";

// Box3D's B3_LINEAR_SLOP at one length unit per meter.
const LINEAR_SLOP = 0.005;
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

for (const [worlds, scale] of [
    [1, 1],
    [8192, 1],
    [8192, 1.83],
]) {
    test.skipIf(!cudaAvailable())(
        `cuda: OP3 ${scale}x stands at its home targets for ${STEPS} steps in ${worlds} worlds`,
        () => {
            const batch = new CudaOp3Batch(worlds, scale);
            const model = op3Model(scale);
            const feet = model.flatMap((body, i) =>
                body.feet.map((foot) => ({ ...foot, body: i + 1 })),
            );
            const ankles = [...new Set(feet.map((foot) => foot.body))];
            let landed = -1,
                lowest = Infinity,
                linear = 0,
                angular = 0;
            try {
                for (let step = 1; step <= STEPS; step++) {
                    batch.applyTargets();
                    batch.step();
                    // Every world has the same inputs; shared() requires them bit-equal.
                    const rows = worlds === 1 ? batch.rows(1) : batch.shared(step, "stand");
                    const bodies = new Float32Array(rows.bodies.buffer);
                    for (const foot of feet) {
                        const { position, rotation } = readPose(bodies, foot.body * BODY_FLOATS);
                        for (const corner of [0, 1, 2, 3, 4, 5, 6, 7]) {
                            const local = foot.center.map(
                                (c, k) => c + ((corner >> k) & 1 ? 1 : -1) * foot.halfExtents[k],
                            );
                            const y = rotate(rotation, local)[1] + position[1];
                            lowest = Math.min(lowest, y);
                            if (y < -LINEAR_SLOP)
                                throw new Error(
                                    `step ${step}: body ${foot.body} foot corner at ${y} m`,
                                );
                        }
                    }
                    for (let b = 1; b <= model.length; b++) {
                        const o = b * BODY_FLOATS;
                        const v = bodies.subarray(o + BODY_LAYOUT.linearVelocity, o + 11);
                        const w = bodies.subarray(o + BODY_LAYOUT.angularVelocity, o + 15);
                        linear = Math.max(linear, Math.hypot(...v));
                        angular = Math.max(angular, Math.hypot(...w));
                    }
                    // The first rows pair the floor with each foot box.
                    const touching = ankles.map((body) =>
                        feet.some(
                            (foot, i) =>
                                foot.body === body && rows.contacts[i * CONTACT_FLOATS + 3],
                        ),
                    );
                    if (landed < 0 && touching.every(Boolean)) landed = step;
                    else if (landed > 0 && !touching.every(Boolean))
                        throw new Error(`step ${step}: a foot left the floor after landing`);
                }
            } finally {
                batch.dispose();
                console.log(
                    `OP3 ${scale}x, ${worlds} worlds: landed at step ${landed}, lowest foot corner ${lowest} m, largest link speeds ${linear} m/s and ${angular} rad/s`,
                );
            }
            expect(landed).toBeGreaterThan(0);
        },
        120_000,
    );
}
