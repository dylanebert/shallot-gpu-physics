import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { BODY_LAYOUT } from "../src";

import { CudaCartpoleBatch, cudaAvailable } from "../src/cuda";

setDefaultTimeout(10 * TIMEOUT.gpu);

test.skipIf(!cudaAvailable())(
    "public body layout reads device reset positions, xyzw rotations and world velocities",
    () => {
        const batch = new CudaCartpoleBatch(2);
        try {
            const states = new Float32Array([0.13, 0.23, -0.37, 0.41, -0.19, -0.31, 0.29, -0.53]);
            batch.reset(new Uint32Array([1, 1]), states);
            const rows = new Float32Array(batch.rows().bodies.buffer);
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
        }
    },
);
