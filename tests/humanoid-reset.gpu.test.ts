import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { ACTION_COUNT } from "../src";
import { BODY_FLOATS } from "../src/scene";
import { HUMANOID_BACKENDS, type HumanoidBackend } from "./humanoid-backend";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 120_000));

for (const backend of HUMANOID_BACKENDS) {
    const run = backend.skip ? test.skip : test;
    run(
        `${backend.name}: humanoid subset reset: 512 of 1024 worlds match a fresh batch; 512 stay bit-equal to an unreset run`,
        async () => {
            const app = await backend.openGpu?.();
            const gpu = app?.world.gpu;
            const device = gpu?.device;
            const errors: string[] = [];
            const onError = (event: GPUUncapturedErrorEvent) => errors.push(event.error.message);
            device?.addEventListener("uncapturederror", onError);
            device?.pushErrorScope("validation");
            const count = 1024;
            const batch = await backend.open(count, gpu);
            const unreset = await backend.open(count, gpu);
            const fresh = await backend.open(count, gpu);
            const bodies = 14 * BODY_FLOATS;
            try {
                // Per-world actions, so every world's motion and contacts differ.
                const actions = (step: number) =>
                    Float32Array.from({ length: count * ACTION_COUNT }, (_, i) =>
                        Math.sin(
                            0.37 * Math.floor(i / ACTION_COUNT) +
                                1.3 * (i % ACTION_COUNT) +
                                0.1 * step,
                        ),
                    );
                const write = (step: number, ...batches: HumanoidBackend[]) => {
                    const a = actions(step);
                    for (const b of batches) b.setActions(a);
                };
                for (let step = 0; step < 90; step++) {
                    write(step, batch, unreset);
                    batch.step();
                    unreset.step();
                }
                const before = await batch.lifecycle();
                expect(
                    before.some((word, i) => i % (before.length / count) === 0 && word > 0),
                ).toBe(true);
                batch.resetSubset(
                    Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0)),
                );
                fresh.resetSubset(new Uint32Array(count).fill(1));
                const bits = (rows: Float32Array) => new Uint32Array(rows.buffer);
                for (let step = 0; step <= 60; step++) {
                    const a = bits(await batch.values()),
                        u = bits(await unreset.values()),
                        f = bits(await fresh.values());
                    for (let w = 0; w < count; w++) {
                        const start = w * bodies,
                            end = start + bodies;
                        expect(a.subarray(start, end)).toEqual(
                            (w % 2 === 0 ? f : u).subarray(start, end),
                        );
                    }
                    write(90 + step, batch, unreset, fresh);
                    batch.step();
                    unreset.step();
                    fresh.step();
                }
                const backendError = await batch.validationError();
                if (backendError) throw new Error(backendError);
                const validationError = await device?.popErrorScope();
                if (validationError) throw new Error(validationError.message);
                expect(errors).toEqual([]);
            } finally {
                batch.dispose();
                unreset.dispose();
                fresh.dispose();
                device?.removeEventListener("uncapturederror", onError);
                app?.dispose();
            }
        },
    );
}
