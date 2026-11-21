import { expect, test } from "bun:test";
import { ANT_ACTION_COUNT, antModel } from "../src/ant-rows";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, BODY_LAYOUT, readPose, rotate } from "../src/scene";

const STEPS = 300;
const FLIP_STEPS = 5;

// Floored A10G peaks: 807 and 2105 rad/s, respectively. These are
// regression limits for this schedule, not a claim that the hinges stay rigid.
for (const [scale, maxOffAxisSpeed] of [
    [1, 1050],
    [0.585, 2700],
]) {
    for (const worlds of [1, 4096]) {
        test.skipIf(!cudaAvailable())(
            `CUDA Ant saturated hinge speeds: ${worlds} worlds at ${scale}`,
            () => {
                const { joints } = antModel(scale);
                const batch = new CudaAntBatch(worlds, scale);
                const actions = new Float32Array(worlds * ANT_ACTION_COUNT);
                let peak = 0;
                try {
                    for (let step = 0; step < STEPS; step++) {
                        if (step % FLIP_STEPS === 0) {
                            actions.fill((step / FLIP_STEPS) % 2 === 0 ? 1 : -1);
                            batch.setActions(actions);
                        }
                        batch.applyActions();
                        batch.step();
                        // Identical actions in every world; shared verifies all rows before readback.
                        const rows =
                            worlds === 1 ? batch.rows(1) : batch.shared(step, "saturation");
                        const bodies = new Float32Array(rows.bodies.buffer);
                        for (const { a, b, axis } of joints) {
                            const parent = a * BODY_FLOATS;
                            const child = b * BODY_FLOATS;
                            const [x, y, z] = rotate(readPose(bodies, parent).rotation, axis);
                            const av = BODY_LAYOUT.angularVelocity;
                            const wx = bodies[child + av] - bodies[parent + av];
                            const wy = bodies[child + av + 1] - bodies[parent + av + 1];
                            const wz = bodies[child + av + 2] - bodies[parent + av + 2];
                            // Magnitude of relative angular velocity perpendicular to the hinge.
                            peak = Math.max(
                                peak,
                                Math.hypot(wy * z - wz * y, wz * x - wx * z, wx * y - wy * x),
                            );
                        }
                    }
                } finally {
                    batch.dispose();
                }
                console.log(
                    `Ant ${scale}x, ${worlds} worlds: peak off-axis hinge speed ${peak} rad/s`,
                );
                expect(peak).toBeLessThanOrEqual(maxOffAxisSpeed);
            },
            120_000,
        );
    }
}
