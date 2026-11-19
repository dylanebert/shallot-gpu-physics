import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { BODY_FLOATS } from "../src/scene";

import { CARTPOLE_BACKENDS } from "./cartpole-backend";

setDefaultTimeout(10 * TIMEOUT.gpu);

for (const backend of CARTPOLE_BACKENDS)
    test.skipIf(!!backend.skip)(
        `${backend.name}: device subset reset: 512 worlds match a fresh batch; 512 retain bit-equal rows`,
        async () => {
            const app = await openGpuApp({
                defaults: false,
                plugins: [{ name: "subset reset test", gpu: {} }],
            });
            const device = app.world.gpu.device;
            const errors: string[] = [];
            const onError = (event: GPUUncapturedErrorEvent) => errors.push(event.error.message);
            device.addEventListener("uncapturederror", onError);
            device.pushErrorScope("validation");
            const count = 1024;
            const batch = await backend.open(count, app.world.gpu);
            const unreset = await backend.open(count, app.world.gpu);
            const fresh = await backend.open(count, app.world.gpu);
            try {
                const forces = Float32Array.from({ length: count }, (_, w) => ((w % 7) - 3) * 3);
                for (const b of [batch, unreset, fresh]) b.setForces(forces);
                for (let step = 0; step < 90; step++) {
                    batch.step();
                    unreset.step();
                }
                const states = Float32Array.from({ length: count * 4 }, (_, i) => {
                    const w = Math.floor(i / 4);
                    return [
                        0.1 * Math.sin(w),
                        0.03 * Math.cos(w),
                        0.02 * Math.sin(w + 1),
                        0.01 * Math.cos(w + 1),
                    ][i % 4];
                });
                batch.resetSubset(
                    Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0)),
                    states,
                );
                fresh.resetSubset(new Uint32Array(count).fill(1), states);
                const initial = await fresh.values();
                // Independent state-to-body reference: do not let two uses of the reset
                // kernel agree with each other while both ignore a supplied lane.
                for (let w = 0; w < count; w++) {
                    const [x, angle, vx, omega] = states.subarray(w * 4, w * 4 + 4);
                    const cart = (w * 3 + 1) * BODY_FLOATS;
                    const pole = cart + BODY_FLOATS;
                    const expected = [
                        [cart, x],
                        [cart + 8, vx],
                        [pole, x - 0.5 * Math.sin(angle)],
                        [pole + 1, 1 + 0.5 * Math.cos(angle)],
                        [pole + 6, Math.sin(angle / 2)],
                        [pole + 7, Math.cos(angle / 2)],
                        [pole + 8, vx - 0.5 * Math.cos(angle) * omega],
                        [pole + 9, -0.5 * Math.sin(angle) * omega],
                        [pole + 14, omega],
                    ];
                    for (const [offset, value] of expected)
                        expect(Math.abs(initial[offset] - value)).toBeLessThan(1e-6);
                }
                for (let step = 0; step <= 30; step++) {
                    const actual = await batch.values();
                    const continuing = await unreset.values();
                    const restarted = await fresh.values();
                    const bits = (rows: Float32Array) => new Uint32Array(rows.buffer);
                    const a = bits(actual),
                        u = bits(continuing),
                        f = bits(restarted);
                    for (let w = 0; w < count; w++) {
                        const start = w * 3 * BODY_FLOATS,
                            end = start + 3 * BODY_FLOATS;
                        expect(a.subarray(start, end)).toEqual(
                            (w % 2 === 0 ? f : u).subarray(start, end),
                        );
                    }
                    batch.step();
                    unreset.step();
                    fresh.step();
                }
                const validationError = await device.popErrorScope();
                if (validationError) throw new Error(validationError.message);
                expect(errors).toEqual([]);
                expect(await batch.validationError()).toBeUndefined();
            } finally {
                batch.dispose();
                unreset.dispose();
                fresh.dispose();
                device.removeEventListener("uncapturederror", onError);
                app.dispose();
            }
        },
    );
