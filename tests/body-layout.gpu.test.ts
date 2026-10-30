import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { BODY_LAYOUT, CartpoleBatch } from "../src";

setDefaultTimeout(10 * TIMEOUT.gpu);

test("public body layout reads device reset positions, xyzw rotations and world velocities", async () => {
    const app = await openGpuApp({
        defaults: false,
        plugins: [{ name: "body layout test", gpu: {} }],
    });
    const device = app.world.gpu.device;
    const batch = new CartpoleBatch(device, 2);
    try {
        const states = new Float32Array([0.13, 0.23, -0.37, 0.41, -0.19, -0.31, 0.29, -0.53]);
        device.queue.writeBuffer(batch.resetStates, 0, states);
        device.queue.writeBuffer(batch.resetMask, 0, new Uint32Array([1, 1]));
        const encoder = device.createCommandEncoder();
        batch.encodeReset(encoder);
        device.queue.submit([encoder.finish()]);
        const rows = await batch.values();
        expect(rows.length).toBe(2 * 3 * BODY_LAYOUT.stride);
        for (let w = 0; w < 2; w++) {
            const [x, angle, vx, omega] = states.subarray(w * 4, w * 4 + 4);
            const expected = [
                {
                    position: [x, 1, 0],
                    rotation: [0, 0, 0, 1],
                    linearVelocity: [vx, 0, 0],
                    angularVelocity: [0, 0, 0],
                },
                {
                    position: [x - 0.5 * Math.sin(angle), 1 + 0.5 * Math.cos(angle), 0],
                    rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
                    linearVelocity: [
                        vx - 0.5 * Math.cos(angle) * omega,
                        -0.5 * Math.sin(angle) * omega,
                        0,
                    ],
                    angularVelocity: [0, 0, omega],
                },
            ];
            for (let b = 1; b <= 2; b++) {
                for (const field of [
                    "position",
                    "rotation",
                    "linearVelocity",
                    "angularVelocity",
                ] as const) {
                    const offset = (w * 3 + b) * BODY_LAYOUT.stride + BODY_LAYOUT[field];
                    for (const [lane, value] of expected[b - 1][field].entries())
                        expect(Math.abs(rows[offset + lane] - value)).toBeLessThan(1e-6);
                }
            }
        }
    } finally {
        batch.dispose();
        app.dispose();
    }
});
