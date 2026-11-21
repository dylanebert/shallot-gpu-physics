import { BERKELEY_HOME } from "../src/berkeley-rows";
import { CONTACT_FLOATS } from "../src/contacts";
import { CudaAntBatch, CudaBerkeleyHumanoidBatch, CudaGo1Batch } from "../src/cuda";

class BerkeleyBenchmark extends CudaBerkeleyHumanoidBatch {
    sampleContacts(histogram: number[]): number {
        const contacts = this.readRows(2, this.worldCount);
        const stride = contacts.length / this.worldCount;
        let total = 0;
        for (let start = 0; start < contacts.length; start += stride) {
            let points = 0;
            for (let i = start; i < start + stride; i += CONTACT_FLOATS) points += contacts[i + 3];
            histogram[points] = (histogram[points] ?? 0) + 1;
            total += points;
        }
        return total / this.worldCount;
    }
}

// Physics only: four substeps at 60 Hz; control uploads are outside timing.
// Qualification on a shared host requires the external GPU lock and load gates.
const worlds = Number(process.argv[2] ?? 8192);
const steps = Number(process.argv[3] ?? 1000);
if (!Number.isSafeInteger(steps) || steps < 1) throw new Error("Invalid rollout length");
const task = process.argv[4] ?? "go1";
const batches = { go1: CudaGo1Batch, ant: CudaAntBatch, berkeley: BerkeleyBenchmark };
if (task !== "go1" && task !== "ant" && task !== "berkeley") {
    throw new Error("Expected go1, ant or berkeley");
}
const controlsPath = process.argv[5];
if (task === "berkeley" && !controlsPath) throw new Error("Berkeley requires Warp controls (.f32)");
const controls = controlsPath ? new Float32Array(await Bun.file(controlsPath).arrayBuffer()) : null;
const frameSize = worlds * BERKELEY_HOME.length;
if (controls && (task !== "berkeley" || controls.length !== steps * frameSize)) {
    throw new Error("Expected Berkeley controls in step, world, actuator order");
}
// Ant holds zero controls; Go1 holds home targets.
const batch = new batches[task](worlds);
const setFrame = (i: number) => {
    if (controls && batch instanceof BerkeleyBenchmark) {
        batch.setTargets(controls.subarray(i * frameSize, (i + 1) * frameSize));
        batch.synchronize();
    }
};
try {
    batch.capture();
    for (let i = 0; i < 32; i++) {
        batch.step();
        batch.synchronize();
    }
    for (const depth of controls ? [1] : [1, steps]) {
        batch.restore();
        batch.synchronize();
        let elapsed = 0;
        for (let start = 0; start < steps; start += depth) {
            setFrame(start);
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
    const histogram: number[] = [];
    const means: number[] = [];
    for (let i = 0; i < steps; i++) {
        setFrame(i);
        batch.profileStep(times);
        if (batch instanceof BerkeleyBenchmark) {
            const window = Math.floor(i / 100);
            means[window] =
                (means[window] ?? 0) +
                batch.sampleContacts(histogram) / Math.min(100, steps - 100 * window);
        }
        labels.forEach((stage, j) => {
            stages[stage] = (stages[stage] ?? 0) + times[j]! / steps;
        });
    }
    console.log(JSON.stringify({ worlds, steps, stageMicrosecondsPerBatchedStep: stages }));
    if (batch instanceof BerkeleyBenchmark) {
        console.log(
            JSON.stringify({
                worlds,
                steps,
                contactPointsHistogram: Array.from(histogram, (count) => count ?? 0),
                meanPointsBy100Steps: means,
            }),
        );
    }
} finally {
    batch.dispose();
}
