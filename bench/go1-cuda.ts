import { CudaAntBatch, CudaGo1Batch } from "../src/cuda";

// Physics only: fixed controls on device, four substeps at 60 Hz.
// Qualification on a shared host requires the external GPU lock and load gates.
const worlds = Number(process.argv[2] ?? 8192);
const steps = Number(process.argv[3] ?? 1000);
if (!Number.isSafeInteger(steps) || steps < 1) throw new Error("Invalid rollout length");
const task = process.argv[4] ?? "go1";
if (task !== "go1" && task !== "ant") throw new Error("Expected go1 or ant");
// Ant holds the default zero controls on device; motor application is still timed.
const batch = task === "ant" ? new CudaAntBatch(worlds) : new CudaGo1Batch(worlds);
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
                depth,
                seconds,
                millisecondsPerBatchedStep: elapsed / steps,
                simSecondsPerSecond: (worlds * steps) / 60 / seconds,
            }),
        );
    }

    // Launch order in native/step.cu. Sum each substep's contribution to its pass.
    const labels = [
        task === "ant" ? "applyActions" : "applyTargets",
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
    console.log(JSON.stringify({ worlds, steps, stageMicrosecondsPerBatchedStep: stages }));
} finally {
    batch.dispose();
}
