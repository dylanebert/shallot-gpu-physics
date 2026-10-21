import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { CartpoleBatch, RagdollBatch } from "../src";
import { BODY_FLOATS } from "../src/scene";
import { hostLoad } from "./load";
import { profileScene } from "./profile";

const runStart = performance.now();
const steps = 1000;
const samples = 3;
let invalidLoad = false;
const plainTicks: Record<string, number> = {};
function gpuClockState(label: string) {
    if (os.platform() !== "linux") return;
    console.log(
        `nvidia-smi ${label}: ${execFileSync("nvidia-smi", [
            "--query-gpu=clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw",
            "--format=csv",
        ])
            .toString()
            .trim()}`,
    );
}
gpuClockState("start");
const startLoad = hostLoad();
console.log(`Run start load: ${JSON.stringify(startLoad)}`);
if (startLoad.competingCpu > 100) throw new Error("Competing CPU exceeds 100%; refusing to start");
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
const workerCount =
    os.platform() === "darwin"
        ? Number(execFileSync("sysctl", ["-n", "hw.perflevel0.physicalcpu"]).toString())
        : new Set(
              execFileSync("lscpu", ["-p=CORE,SOCKET"])
                  .toString()
                  .split("\n")
                  .filter((line) => line && !line.startsWith("#")),
          ).size;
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
const workers = makeWorkers();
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
async function cpu(readback: boolean, ticks: number) {
    const start = performance.now();
    await Promise.all(workers.map((w) => request(w, { kind: "step", steps: ticks, readback })));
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
        cpuWave: 1,
        cpuSampleBudgetSeconds: 0.5,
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
    "Boundaries: GPU no-readback = first queue.submit to last onSubmittedWorkDone (includes subsequent encoding/submission); GPU readback = same plus gather/map/copy/unmap of one quaternion/world/step. CPU = command fan-out through all worker completions; readback additionally transfers one quaternion/world/step to main. Construction, shader compilation and warm-up excluded. GPU warm-up: >=2 seconds on each largest-so-far built count including observation; CPU warm-up per resident set: five 1000-step rollouts on retained WASM instances (last with observation). Restore/reset to identical starts before EACH measured rollout; no resets within a rollout. CPU wave fixed at one World/worker; minimum 0.5 seconds stepping per sample in complete 1000-step original-start rollouts; aggregate executed world-steps divided by summed fan-out/completion wall times. This count-independent wave-1 rate represents the 1024-world baseline and is reused, not remeasured, at larger GPU counts. Build/warm-up/restore and setup GC excluded. Three samples per boundary, medians with min/max spread; order alternates per sample. 60 Hz, four substeps; sleeping disabled on every reference body; world.tick() on one Bun worker per performance core, with each World's internal physics worker pool disabled (workerCount=0). Public pre-step physics systems materialize bodies/joints before snapshots, excluding that scene construction on CPU as on GPU.",
);
console.log(
    "Differences (apply to EVERY row): GPU ground = clipped top-face manifold, CPU = general capsule/hull; GPU fixed colors over all potential pairs, CPU evolving active graph; GPU no sleeping (CPU explicitly disabled); GPU no CCD (CPU default on); GPU no contact recycling (CPU default on); GPU brute-force persistent pair rows, CPU incremental broad phase; GPU no events, CPU contact events disabled; GPU quaternion gather/map vs CPU ECS quaternion extraction + worker transfer. No general hull/ground-edge path on GPU.",
);
console.log(
    "scene | worlds | GPU no-readback ws/s | CPU no-readback ws/s | GPU observation ws/s | CPU observation ws/s",
);
try {
    console.log(
        "One-World diagnostic (not the throughput timer): physics step system includes pose upload, Box3D step and result/event publication; rest includes authoring/constraint sync, Transform and scheduler. Kernel phase sum is pairs+collide+solve+sensors, not the whole step system. Timings in microseconds: five medians of 180-step original-start rollouts after two paired warm-ups, unprofiled/profiled alternating, restore and GC excluded. Profiling instrumentation enabled only for diagnostic breakdown. Per-row CPU step-only and kernel-phase ws/s are DIAGNOSTIC-NORMALIZED ESTIMATES: measured CPU no-readback median divided by the isolated one-World profiled tick fraction; not direct parallel Box3D timings. Kernel phase sum omits unprofiled kernel overhead, so its estimate is an optimistic ceiling, not measured throughput.",
    );
    for (const scene of ["cartpole", "ragdoll"]) {
        const diagnostic = await profileScene(scene, 180);
        console.log(`diagnostic ${JSON.stringify(diagnostic)}`);
        plainTicks[scene] = diagnostic.plainTickUs;
        await build(scene, 1);
        const cpuRates: number[][] = [[], []];
        for (let sample = 0; sample < samples; sample++) {
            for (const index of sample % 2 ? [1, 0] : [0, 1]) {
                let seconds = 0;
                let work = 0;
                do {
                    await restore();
                    seconds += await cpu(Boolean(index), steps);
                    work += workerCount * steps;
                } while (seconds < 0.5);
                cpuRates[index]!.push(work / seconds);
                const load = hostLoad();
                invalidLoad ||= load.competingCpu > 100;
                console.log(
                    `CPU boundary load ${JSON.stringify({ scene, sample, boundary: index ? "observation" : "no-readback", ...load })}`,
                );
            }
        }
        const cpuResults = cpuRates.map(summary);
        console.log(
            `CPU ${scene}/1024 (wave-1 rate, 0.5s minimum stepping/sample): ${JSON.stringify(cpuResults)}`,
        );
        let previous = 0;
        for (let count = 1024; ; count *= 2) {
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
            // This is the largest count built so far. Warm it for >=2s, including observation.
            const warmStart = performance.now();
            let warmRollouts = 0;
            do {
                batch.reset();
                await gpu(true, steps);
                warmRollouts++;
            } while (performance.now() - warmStart < 2000);
            console.log(
                `GPU warm-up ${scene}/${count}: ${warmRollouts} rollouts, ${((performance.now() - warmStart) / 1000).toFixed(2)} s`,
            );
            const rates: number[][] = [[], [], [], []];
            for (let sample = 0; sample < samples; sample++) {
                const measured = await (async () => {
                    const result = [0, 0, 0, 0];
                    for (const index of sample % 2 ? [1, 0] : [0, 1]) {
                        batch.reset();
                        await device.queue.onSubmittedWorkDone();
                        Bun.gc(true);
                        result[index * 2] = (count * steps) / (await gpu(Boolean(index), steps));
                    }
                    result[1] = cpuResults[0]!.median;
                    result[3] = cpuResults[1]!.median;
                    return result;
                })();
                measured.forEach((value, i) => {
                    rates[i]!.push(value);
                });
            }
            const results = rates.map(summary);
            const physicsFraction = diagnostic.physicsStepSystemUs / diagnostic.profiledTickUs;
            const kernelFraction =
                diagnostic.kernelPairsCollideSolveSensorsUs / diagnostic.profiledTickUs;
            console.log(
                `${scene} | ${count} | ${results.map((n) => n.median.toFixed(1)).join(" | ")} | CPU step-only estimate ${(results[1]!.median / physicsFraction).toFixed(1)} | CPU kernel-phase estimate ${(results[1]!.median / kernelFraction).toFixed(1)} | CPU reused wave-1 estimate from 1024`,
            );
            console.log(`samples ${scene}/${count}: ${JSON.stringify(results)}`);
            batch.dispose();
            observation.destroy();
            staging.destroy();
            if (previous && results[0]!.median < previous * 1.1) {
                console.log(
                    `${scene}: stopped at ${count}: no-readback gain ${((results[0]!.median / previous - 1) * 100).toFixed(2)}% < 10%`,
                );
                break;
            }
            previous = results[0]!.median;
        }
    }
    const endLoad = hostLoad();
    console.log(`Run end load: ${JSON.stringify(endLoad)}`);
    invalidLoad ||= endLoad.competingCpu > 100;
    gpuClockState("end");
    console.log(`Summary one-World plain tick us: ${JSON.stringify(plainTicks)}`);
    console.log(
        `Run ${invalidLoad ? "INVALID" : "valid"}; elapsed total ${((performance.now() - runStart) / 1000).toFixed(2)} s`,
    );
    if (invalidLoad) process.exitCode = 1;
    console.log(`Observation checksum (consumed, not a parity assertion): ${checksum}`);
} finally {
    for (const worker of workers) worker.terminate();
    device.destroy();
}
