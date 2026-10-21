import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { CartpoleBatch, RagdollBatch } from "../src";
import { BODY_FLOATS } from "../src/scene";
import { hostLoad, quietSample } from "./load";
import { profileScene } from "./profile";

const steps = 180;
const samples = 7;
const maxWorlds = Number(process.env.BENCH_MAX_WORLDS ?? 4096);
if (!Number.isSafeInteger(maxWorlds) || maxWorlds < 1024)
    throw new Error("BENCH_MAX_WORLDS must be an integer >= 1024");
console.log(`Run start load: ${JSON.stringify(hostLoad())}`);
function summary(values: number[]) {
    const sorted = values.toSorted((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)]!;
    return {
        median,
        min: sorted[0]!,
        max: sorted.at(-1)!,
        spreadPercent: ((sorted.at(-1)! - sorted[0]!) / median) * 100,
    };
}
const workerCount = Number(execFileSync("sysctl", ["-n", "hw.perflevel0.physicalcpu"]).toString());
const shallot = await Bun.file(
    new URL("../node_modules/@dylanebert/shallot/package.json", import.meta.url),
).json();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice();
device.addEventListener("uncapturederror", (event) => {
    throw new Error(event.error.message);
});
const makeWorkers = () =>
    Array.from(
        { length: workerCount },
        () => new Worker(new URL("./worker.ts", import.meta.url).href),
    );
let workers = makeWorkers();
let checksum = 0;
function request(worker: Worker, data: object): Promise<void> {
    return new Promise((resolve, reject) => {
        worker.onerror = (event) => reject(new Error(event.message));
        worker.onmessage = ({ data }) => {
            if (data.error) reject(new Error(data.error));
            else if (data.observation) checksum += data.observation[3] ?? 0;
            else resolve();
        };
        worker.postMessage(data);
    });
}
async function build(scene: string, size: number) {
    await Promise.all(workers.map((w) => request(w, { kind: "build", scene, count: size, steps })));
}
async function restore() {
    await Promise.all(workers.map((w) => request(w, { kind: "restore" })));
}
async function sweep(scene: string) {
    const pinned = process.env[`BENCH_WAVE_${scene.toUpperCase()}`];
    if (pinned !== undefined) {
        const size = Number(pinned);
        if (![1, 4, 16, 64, 128].includes(size))
            throw new Error("Pinned wave must be a swept size");
        console.log(
            `selected ${scene}: ${size} Worlds/worker, pinned from a prior printed sweep; not retuned in this invocation`,
        );
        await build(scene, size);
        return size;
    }
    const candidates = [];
    for (const size of [1, 4, 16, 64, 128]) {
        await build(scene, size);
        const rates: number[][] = [[], []];
        for (let sample = 0; sample < 3; sample++) {
            for (const index of sample % 2 ? [1, 0] : [0, 1]) {
                rates[index]!.push(
                    await quietSample(`sweep ${scene}/${size}/${sample}/${index}`, async () => {
                        await restore();
                        return (size * workerCount * steps) / (await cpu(Boolean(index), steps));
                    }),
                );
            }
        }
        const results = rates.map(summary);
        candidates.push({
            size,
            results,
            score: Math.sqrt(results[0]!.median * results[1]!.median),
        });
        console.log(`sweep ${scene}: ${JSON.stringify(candidates.at(-1))}`);
    }
    const best = candidates.toSorted((a, b) => b.score - a.score)[0]!;
    console.log(
        `selected ${scene}: ${best.size} Worlds/worker, best geometric mean of both boundary medians in sweep [1,4,16,64,128], 3 samples each`,
    );
    // Do not retain the large-sweep heaps while timing the winning small resident set.
    for (const worker of workers) worker.terminate();
    workers = makeWorkers();
    await build(scene, best.size);
    return best.size;
}
async function cpuWaves(size: number, count: number, order: number) {
    const elapsed = [0, 0];
    const shares = workers.map(
        (_, i) => Math.floor(count / workerCount) + (i < count % workerCount ? 1 : 0),
    );
    for (let offset = 0; offset < Math.max(...shares); offset += size) {
        const counts = shares.map((n) => Math.max(0, Math.min(size, n - offset)));
        for (const index of order % 2 ? [1, 0] : [0, 1]) {
            await restore();
            elapsed[index]! += await cpu(Boolean(index), steps, counts);
        }
    }
    return elapsed.map((seconds) => (count * steps) / seconds);
}
async function cpu(readback: boolean, ticks: number, counts?: number[]) {
    const start = performance.now();
    await Promise.all(
        workers.map((w, i) =>
            request(w, { kind: "step", steps: ticks, readback, count: counts?.[i] }),
        ),
    );
    return (performance.now() - start) / 1000;
}
console.log(
    JSON.stringify({
        host: `${os.cpus()[0]?.model}, ${os.type()} ${os.release()}, ${os.totalmem() / 2 ** 30} GiB`,
        bun: Bun.version,
        shallot: shallot.version,
        workers: workerCount,
        steps,
        samples,
        maxWorlds,
        GPUAdapterInfo: Object.fromEntries(
            [
                "vendor",
                "architecture",
                "device",
                "description",
                "isFallbackAdapter",
                "subgroupMinSize",
                "subgroupMaxSize",
            ].map((k) => [k, (adapter?.info as unknown as Record<string, unknown>)?.[k]]),
        ),
        limits: {
            storage: device.limits.maxStorageBufferBindingSize,
            workgroups: device.limits.maxComputeWorkgroupsPerDimension,
        },
    }),
);
console.log(
    "Boundaries: GPU no-readback = first queue.submit to last onSubmittedWorkDone (includes subsequent encoding/submission); GPU readback = same plus gather/map/copy/unmap of one quaternion/world/step. CPU = command fan-out through all worker completions; readback additionally transfers one quaternion/world/step to main. Construction, shader compilation and warm-up excluded. GPU warm-up: 180 steps including observation; CPU warm-up per resident set: five 180-step rollouts on retained WASM instances (last with observation). Restore/reset to identical starts before EACH measured rollout; no resets within a rollout. CPU wave size selected by sweep (<=128, Box3D B3_MAX_WORLDS); warmed resident Worlds reused via original snapshots between waves; wall stepping times summed across waves, excluding build/warm-up/restore and setup GC. Seven full-count samples per boundary, medians with min/max spread; order alternates per sample to avoid observation always running later. 60 Hz, four substeps; sleeping disabled on every reference body; world.tick() on one Bun worker per performance core, with each World's internal physics worker pool disabled (workerCount=0). Public pre-step physics systems materialize bodies/joints before snapshots, excluding that scene construction on CPU as on GPU.",
);
console.log(
    "Differences (apply to EVERY row): GPU ground = clipped top-face manifold, CPU = general capsule/hull; GPU fixed colors over all potential pairs, CPU evolving active graph; GPU no sleeping (CPU explicitly disabled); GPU no CCD (CPU default on); GPU no contact recycling (CPU default on); GPU brute-force persistent pair rows, CPU incremental broad phase; GPU no events, CPU contact events disabled; GPU quaternion gather/map vs CPU ECS quaternion extraction + worker transfer. No general hull/ground-edge path on GPU.",
);
console.log(
    "scene | worlds | GPU no-readback ws/s | CPU no-readback ws/s | GPU observation ws/s | CPU observation ws/s",
);
try {
    console.log(
        "One-World diagnostic (not the throughput timer): physics step system includes pose upload, Box3D step and result/event publication; rest includes authoring/constraint sync, Transform and scheduler. Kernel phase sum is pairs+collide+solve+sensors, not the whole step system. Timings in microseconds: 21 medians of 180-step original-start rollouts after five paired warm-ups, unprofiled/profiled alternating, restore and GC excluded. Profiling instrumentation enabled only for diagnostic breakdown. Per-row CPU step-only and kernel-phase ws/s are DIAGNOSTIC-NORMALIZED ESTIMATES: measured CPU no-readback median divided by the isolated one-World profiled tick fraction; not direct parallel Box3D timings. Kernel phase sum omits unprofiled kernel overhead, so its estimate is an optimistic ceiling, not measured throughput.",
    );
    for (const scene of ["cartpole", "ragdoll"]) {
        const diagnostic = await quietSample(`diagnostic ${scene}`, () =>
            profileScene(scene, steps),
        );
        console.log(`diagnostic ${JSON.stringify(diagnostic)}`);
        const size = await sweep(scene);
        for (
            let count = 1024;
            count <= maxWorlds;
            count = count === 1024 ? 4096 : count === 4096 ? 16384 : count * 2
        ) {
            device.pushErrorScope("validation");
            let batch: CartpoleBatch | RagdollBatch;
            try {
                batch =
                    scene === "cartpole"
                        ? new CartpoleBatch(device, count)
                        : new RagdollBatch(device, count);
            } catch (error) {
                await device.popErrorScope();
                if (!(error instanceof Error) || error.message !== "batch exceeds device limits")
                    throw error;
                console.log(
                    `${scene}: ${count} worlds refused: ${error.message}; stopping this scene (default WebGPU limits).`,
                );
                break;
            }
            const error = await device.popErrorScope();
            if (error) throw new Error(error.message);
            const observation = device.createBuffer({
                size: count * 16,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            });
            const staging = device.createBuffer({
                size: count * 16,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const module = device.createShaderModule({
                code: `
                @group(0) @binding(0) var<storage,read> bodies: array<vec4f>;
                @group(0) @binding(1) var<storage,read_write> observations: array<vec4f>;
                @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
                    if id.x < ${count}u { observations[id.x] = bodies[(id.x * ${scene === "cartpole" ? 3 : 15}u + 1u) * ${BODY_FLOATS / 4}u + 1u]; }
                }`,
            });
            const pipeline = device.createComputePipeline({ layout: "auto", compute: { module } });
            const group = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [batch.bodies, observation].map((buffer, binding) => ({
                    binding,
                    resource: { buffer },
                })),
            });
            async function gpu(readback: boolean, ticks: number) {
                let start = 0;
                for (let step = 0; step < ticks; step++) {
                    const encoder = device.createCommandEncoder();
                    batch.encode(encoder);
                    if (readback) {
                        const pass = encoder.beginComputePass();
                        pass.setPipeline(pipeline);
                        pass.setBindGroup(0, group);
                        pass.dispatchWorkgroups(Math.ceil(count / 64));
                        pass.end();
                        encoder.copyBufferToBuffer(observation, 0, staging, 0, count * 16);
                    }
                    const commands = encoder.finish();
                    if (step === 0) start = performance.now();
                    device.queue.submit([commands]);
                    if (readback) {
                        await staging.mapAsync(GPUMapMode.READ);
                        const values = new Float32Array(staging.getMappedRange()).slice();
                        checksum += values[3]!;
                        staging.unmap();
                    }
                }
                await device.queue.onSubmittedWorkDone();
                return (performance.now() - start) / 1000;
            }
            // Warm both paths, including the observation pipeline, then start fresh.
            await gpu(true, steps);
            const rates: number[][] = [[], [], [], []];
            for (let sample = 0; sample < samples; sample++) {
                const measured = await quietSample(`${scene}/${count}/${sample}`, async () => {
                    const result = [0, 0, 0, 0];
                    for (const index of sample % 2 ? [1, 0] : [0, 1]) {
                        batch.reset();
                        await device.queue.onSubmittedWorkDone();
                        Bun.gc(true);
                        result[index * 2] = (count * steps) / (await gpu(Boolean(index), steps));
                    }
                    const cpuRates = await cpuWaves(size, count, sample);
                    result[1] = cpuRates[0]!;
                    result[3] = cpuRates[1]!;
                    return result;
                });
                measured.forEach((value, i) => {
                    rates[i]!.push(value);
                });
            }
            const results = rates.map(summary);
            const physicsFraction = diagnostic.physicsStepSystemUs / diagnostic.profiledTickUs;
            const kernelFraction =
                diagnostic.kernelPairsCollideSolveSensorsUs / diagnostic.profiledTickUs;
            console.log(
                `${scene} | ${count} | ${results.map((n) => n.median.toFixed(1)).join(" | ")} | CPU step-only estimate ${(results[1]!.median / physicsFraction).toFixed(1)} | CPU kernel-phase estimate ${(results[1]!.median / kernelFraction).toFixed(1)} | wave ${size}`,
            );
            console.log(`samples ${scene}/${count}: ${JSON.stringify(results)}`);
            batch.dispose();
            observation.destroy();
            staging.destroy();
        }
        console.log(
            `${scene}: stopped after largest completed count <= ${maxWorlds} (person-authorized time cap, not adapter exhaustion). Set BENCH_MAX_WORLDS to continue doubling.`,
        );
    }
    console.log(`Run end load: ${JSON.stringify(hostLoad())}`);
    console.log(`Observation checksum (consumed, not a parity assertion): ${checksum}`);
} finally {
    for (const worker of workers) worker.terminate();
    device.destroy();
}
