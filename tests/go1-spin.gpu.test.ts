import { test as bunTest, expect } from "bun:test";
import { GO1_HOME } from "../src";
import { BODY_FLOATS } from "../src/scene";
import { GO1_BACKENDS } from "./go1-backend";

for (const backend of GO1_BACKENDS) {
    const test = bunTest.skipIf(backend.skip ?? false);
    test(`${backend.name}: Go1 bounds body angular speed under batched sinusoidal targets`, async () => {
        const worlds = 8192;
        const batch = await backend.open(worlds);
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
                batch.setTargets(targets);
                batch.step();
                const rows = new Float32Array((await batch.rows()).bodies.buffer);
                for (let o = 0; o < rows.length; o += BODY_FLOATS) {
                    if (rows[o + 24] === 0) continue; // Static ground.
                    peak = Math.max(peak, Math.hypot(rows[o + 12], rows[o + 13], rows[o + 14]));
                }
            }
            console.info(`Go1 peak angular speed: ${peak} rad/s`);
            expect(peak).toBeLessThan(200);
        } finally {
            batch.dispose();
        }
    }, 60_000);
}
