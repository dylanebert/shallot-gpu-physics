import { expect, test } from "bun:test";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";

test.skipIf(!cudaAvailable())("CUDA Ant uses Box3D's 16-substep timing", () => {
    const batch = new CudaAntBatch(1);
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
});
