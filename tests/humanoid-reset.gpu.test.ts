import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { ACTION_COUNT, HumanoidBatch } from "../src";
import { BODY_FLOATS } from "../src/scene";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 120_000));

test("humanoid subset reset: 512 of 1024 worlds match a fresh batch; 512 stay bit-equal to an unreset run", async () => {
    const app = await openGpuApp({
        defaults: false,
        plugins: [{ name: "humanoid subset reset test", gpu: {} }],
    });
    const device = app.world.gpu.device;
    const errors: string[] = [];
    const onError = (event: GPUUncapturedErrorEvent) => errors.push(event.error.message);
    device.addEventListener("uncapturederror", onError);
    device.pushErrorScope("validation");
    const count = 1024;
    const batch = new HumanoidBatch(device, count);
    const unreset = new HumanoidBatch(device, count);
    const fresh = new HumanoidBatch(device, count);
    const bodies = 14 * BODY_FLOATS;
    try {
        // Per-world actions, so every world's motion and contacts differ.
        const actions = (step: number) =>
            Float32Array.from({ length: count * ACTION_COUNT }, (_, i) =>
                Math.sin(
                    0.37 * Math.floor(i / ACTION_COUNT) + 1.3 * (i % ACTION_COUNT) + 0.1 * step,
                ),
            );
        const write = (step: number, ...batches: HumanoidBatch[]) => {
            const a = actions(step);
            for (const b of batches) device.queue.writeBuffer(b.actions, 0, a);
        };
        for (let step = 0; step < 90; step++) {
            write(step, batch, unreset);
            batch.step();
            unreset.step();
        }
        const before = await batch.lifecycle();
        expect(before.some((word, i) => i % (before.length / count) === 0 && word > 0)).toBe(true);
        device.queue.writeBuffer(
            batch.resetMask,
            0,
            Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0)),
        );
        device.queue.writeBuffer(fresh.resetMask, 0, new Uint32Array(count).fill(1));
        const encoder = device.createCommandEncoder();
        batch.encodeReset(encoder);
        fresh.encodeReset(encoder);
        device.queue.submit([encoder.finish()]);
        const bits = (rows: Float32Array) => new Uint32Array(rows.buffer);
        for (let step = 0; step <= 60; step++) {
            const a = bits(await batch.values()),
                u = bits(await unreset.values()),
                f = bits(await fresh.values());
            for (let w = 0; w < count; w++) {
                const start = w * bodies,
                    end = start + bodies;
                expect(a.subarray(start, end)).toEqual((w % 2 === 0 ? f : u).subarray(start, end));
            }
            write(90 + step, batch, unreset, fresh);
            batch.step();
            unreset.step();
            fresh.step();
        }
        const validationError = await device.popErrorScope();
        if (validationError) throw new Error(validationError.message);
        expect(errors).toEqual([]);
    } finally {
        batch.dispose();
        unreset.dispose();
        fresh.dispose();
        device.removeEventListener("uncapturederror", onError);
        app.dispose();
    }
});
