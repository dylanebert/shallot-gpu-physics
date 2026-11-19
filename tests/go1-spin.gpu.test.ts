import { expect, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { GO1_HOME, Go1Batch } from "../src";
import { BODY_FLOATS } from "../src/scene";

test("Go1 bounds body angular speed under batched sinusoidal targets", async () => {
    const app = await openGpuApp({
        defaults: false,
        plugins: [{ name: "Go1 spin test", gpu: {} }],
    });
    const device = app.world.gpu.device;
    const worlds = 8192;
    const batch = new Go1Batch(device, worlds);
    const targets = new Float32Array(worlds * GO1_HOME.length);
    try {
        let peak = 0;
        for (let step = 0; step < 130; step++) {
            for (let w = 0; w < worlds; w++) {
                for (const [j, home] of GO1_HOME.entries()) {
                    targets[w * GO1_HOME.length + j] =
                        home + 0.5 * 0.55 * Math.sin(0.19 * step + 0.54 * j + 0.017 * w);
                }
            }
            device.queue.writeBuffer(batch.targets, 0, targets);
            batch.step();
            const rows = await batch.values();
            for (let o = 0; o < rows.length; o += BODY_FLOATS) {
                if (rows[o + 24] === 0) continue; // Static ground.
                peak = Math.max(peak, Math.hypot(rows[o + 12], rows[o + 13], rows[o + 14]));
            }
        }
        console.info(`Go1 peak angular speed: ${peak} rad/s`);
        expect(peak).toBeLessThan(200);
    } finally {
        batch.dispose();
        app.dispose();
    }
}, 60_000);
