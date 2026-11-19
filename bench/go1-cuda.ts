import { CudaGo1Batch } from "../src/cuda";

// Match go1.ts: home targets on device, four substeps at 60 Hz, physics only.
// Qualification on a shared host requires the external GPU lock and load gates.
const worlds = Number(process.argv[2] ?? 8192);
const steps = Number(process.argv[3] ?? 1000);
if (!Number.isSafeInteger(steps) || steps < 1) throw new Error("Invalid rollout length");
const noFmad = process.env.SHALLOT_CUDA_NOFMAD === "1";
const batch = new CudaGo1Batch(worlds);
try {
    batch.capture();
    for (let i = 0; i < 32; i++) {
        batch.step();
        batch.synchronize();
    }
    for (const depth of [1, steps]) {
        batch.restore();
        batch.synchronize();
        let elapsed = 0;
        for (let start = 0; start < steps; start += depth) {
            const before = performance.now();
            for (let i = 0; i < depth; i++) batch.step();
            batch.synchronize();
            elapsed += performance.now() - before;
        }
        const seconds = elapsed / 1000;
        console.log(
            JSON.stringify({
                worlds,
                steps,
                noFmad,
                depth,
                seconds,
                simSecondsPerSecond: (worlds * steps) / 60 / seconds,
            }),
        );
    }

    // Launch order in native/step.cu. Sum each substep's contribution to its pass.
    const labels = [
        "applyTargets",
        "prepareBodies",
        "prepareJoints",
        "updatePairs",
        "prepareContacts",
        "updateGraph",
        ...Array.from({ length: 4 }, () => [
            "velocities",
            "warmColored",
            "solveColored",
            "positions",
            "relaxColored",
        ]).flat(),
        "restitutionColored",
        "storeContacts",
        "finalize",
        "finalizeShapes",
    ];
    const times = new Float32Array(labels.length);
    const stages: Record<string, number> = {};
    batch.restore();
    batch.synchronize();
    for (let i = 0; i < steps; i++) {
        batch.profileStep(times);
        labels.forEach((stage, j) => {
            stages[stage] = (stages[stage] ?? 0) + times[j]! / steps;
        });
    }
    console.log(JSON.stringify({ worlds, steps, noFmad, stageMicrosecondsPerBatchedStep: stages }));
} finally {
    batch.dispose();
}
