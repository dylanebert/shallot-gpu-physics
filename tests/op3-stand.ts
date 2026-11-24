import { expect, test } from "bun:test";
import { CONTACT_FLOATS } from "../src/contacts";
import { CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { op3Model } from "../src/op3";
import { BODY_FLOATS, BODY_LAYOUT, readPose, rotate } from "../src/scene";

// Box3D's B3_LINEAR_SLOP at one length unit per meter.
const LINEAR_SLOP = 0.005;
const STEPS = 1000;

export function registerOp3Stand(worlds: number, scale: number) {
    test.skipIf(!cudaAvailable())(
        `cuda: OP3 ${scale}x stands at its home targets for ${STEPS} steps in ${worlds} worlds`,
        () => {
            const batch = new CudaOp3Batch(worlds, scale);
            const model = op3Model(scale);
            const feet = model.flatMap((body, i) =>
                body.feet.map((foot) => ({ ...foot, body: i + 1 })),
            );
            const ankles = [...new Set(feet.map((foot) => foot.body))];
            const pairs = batch.rows(1).contacts;
            const floorRows = ankles.map((body) => {
                const rows: number[] = [];
                for (let i = 0; i < pairs.length; i += CONTACT_FLOATS)
                    if (pairs[i] === 0 && pairs[i + 1] === body) rows.push(i);
                return rows;
            });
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
                    const touching = floorRows.map((offsets) =>
                        offsets.some((i) => rows.contacts[i + 3] > 0),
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
