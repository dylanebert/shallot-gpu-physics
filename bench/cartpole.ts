import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { CartpoleBatch, HumanoidBatch, RagdollBatch } from "../src";
import { GpuLoadGate } from "./gpu-load";
import { hostLoad } from "./load";

const steps = 1000;
const args = process.argv.slice(2);
const diagnostic = args[0] === "--diagnostic";
if (diagnostic) args.shift();
if (diagnostic && os.platform() !== "darwin") throw new Error("Ungated diagnostics are Mac-only");
const scene = ["ragdoll", "humanoid"].includes(args[0] ?? "") ? args.shift()! : "cartpole";
const counts = args.map(Number);
if (!counts.length)
    counts.push(
        ...(scene === "humanoid" ? [2048] : [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]),
    );
let invalid = false;
function load(label: string) {
    const snapshot = hostLoad();
    console.log(JSON.stringify({ label, ...snapshot }));
    invalid ||= snapshot.competingCpu > 100;
    return snapshot.competingCpu;
}
if (load("start") > 100 && !diagnostic)
    throw new Error("Competing CPU exceeds 100%; refusing to start");
function clocks() {
    if (os.platform() === "linux")
        console.log(
            execFileSync("nvidia-smi", [
                "--query-gpu=name,driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv",
            ])
                .toString()
                .trim(),
        );
}
clocks();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
if (!adapter.features.has("timestamp-query")) throw new Error("timestamp-query required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
device.addEventListener("uncapturederror", (event) => {
    throw new Error(event.error.message);
});
const shallot = await Bun.file(
    new URL("../node_modules/@dylanebert/shallot/package.json", import.meta.url),
).json();
console.log(
    JSON.stringify({
        host: os.hostname(),
        cpu: os.cpus()[0]?.model,
        os: `${os.type()} ${os.release()}`,
        bun: Bun.version,
        shallot: shallot.version,
        adapter: Object.fromEntries(
            ["vendor", "architecture", "device", "description", "isFallbackAdapter"].map((k) => [
                k,
                (adapter.info as unknown as Record<string, unknown>)[k],
            ]),
        ),
        steps,
        counts,
        scene,
        diagnostic,
        limits: {
            maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
            maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
        },
    }),
);
console.log(
    "Boundaries: synchronized = sum of 1000 per-step submit-to-queue-completion wall intervals, encoding excluded, like testspeed's captured-step launch+synchronize; WebGPU submits newly encoded command buffers, not a reusable CUDA graph. Asynchronous = first submit through final queue completion of one 1000-step rollout, including subsequent encoding/submission, without intermediate waits. Both exclude compilation, reset and warm-up; neither reads state back. Timestamp diagnostic is a separate original-start 1000-step rollout, summed per-dispatch GPU durations; query resolve/map excluded. No resets or host action writes within rollouts. Humanoid holds all 21 controls at +0.25, applying motor torques on device each step; other scenes have no actions. Port dt=1/60, four substeps; humanoid XML dt=0.005 (cartpole 0.01). Humanoid translation groups hinges into cone limits, loses twist, uses one spring per group and no armature; MuJoCo reduced-coordinate and Box3D maximal-coordinate solvers differ. testspeed default world count is 8192; other counts explicitly selected on both paths.",
);
const gpuGate =
    !diagnostic && os.platform() === "linux"
        ? new GpuLoadGate(process.pid, (value) => console.log(JSON.stringify(value)))
        : undefined;
await gpuGate?.start();
try {
    for (const count of counts) {
        const batch =
            scene === "humanoid"
                ? new HumanoidBatch(device, count)
                : scene === "ragdoll"
                  ? new RagdollBatch(device, count)
                  : new CartpoleBatch(device, count);
        if (batch instanceof HumanoidBatch)
            device.queue.writeBuffer(batch.actions, 0, new Float32Array(count * 21).fill(0.25));
        console.log(
            JSON.stringify({ count, bodyBytes: batch.bodies.size, jointBytes: batch.joints.size }),
        );
        async function rollout(synchronized: boolean) {
            let ms = 0;
            let rolloutStart = 0;
            let encodingMs = 0;
            const intervals: number[] = [];
            const wallStartMs = Date.now();
            const clockStart = performance.now();
            const stepTimings: {
                startMs: number;
                encodingMs: number;
                submitMs: number;
                completionMs: number;
            }[] = [];
            for (let i = 0; i < steps; i++) {
                const encodingStart = performance.now();
                const encoder = device.createCommandEncoder();
                batch.encode(encoder);
                const commands = encoder.finish();
                const encodedMs = performance.now() - encodingStart;
                encodingMs += encodedMs;
                if (i === 0) rolloutStart = performance.now();
                const start = performance.now();
                device.queue.submit([commands]);
                const submitted = performance.now();
                if (synchronized) {
                    await device.queue.onSubmittedWorkDone();
                    const done = performance.now();
                    const elapsed = done - start;
                    stepTimings.push({
                        startMs: start - clockStart,
                        encodingMs: encodedMs,
                        submitMs: submitted - start,
                        completionMs: done - submitted,
                    });
                    ms += elapsed;
                    intervals.push(elapsed);
                }
            }
            if (!synchronized) {
                await device.queue.onSubmittedWorkDone();
                ms = performance.now() - rolloutStart;
            }
            const sorted = intervals.toSorted((a, b) => a - b);
            return {
                ms,
                encodingMs,
                wallStartMs,
                stepTimings: synchronized ? stepTimings : undefined,
                queueIntervals: synchronized
                    ? {
                          quartileTotalsMs: Array.from({ length: 4 }, (_, q) =>
                              intervals
                                  .slice(q * 250, (q + 1) * 250)
                                  .reduce((sum, n) => sum + n, 0),
                          ),
                          p50: sorted[499],
                          p95: sorted[949],
                          p99: sorted[989],
                          max: sorted[999],
                      }
                    : undefined,
            };
        }
        for (const synchronized of [true, false]) {
            const boundary = synchronized ? "synchronized" : "asynchronous";
            const warm = performance.now();
            do {
                batch.reset();
                await device.queue.onSubmittedWorkDone();
                await rollout(synchronized);
            } while (performance.now() - warm < 2000);
            batch.reset();
            await device.queue.onSubmittedWorkDone();
            gpuGate?.window(boundary, "begin", count);
            const measurement = await rollout(synchronized);
            gpuGate?.window(boundary, "end", count);
            const { ms } = measurement;
            console.log(
                JSON.stringify({
                    count,
                    boundary,
                    ...measurement,
                    worldStepsPerSecond: (count * steps * 1000) / ms,
                    simulatedSecondsPerSecond: (count * steps * 1000) / ms / 60,
                }),
            );
            load(`after ${count} ${boundary}`);
        }
        const query = device.createQuerySet({ type: "timestamp", count: 4096 });
        const resolve = device.createBuffer({
            size: 4096 * 8,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        const read = device.createBuffer({
            size: 4096 * 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const totals: Record<string, number> = {};
        batch.reset();
        await device.queue.onSubmittedWorkDone();
        gpuGate?.window("timestamp-profile", "begin", count);
        for (let i = 0; i < steps; i++) {
            const names: string[] = [];
            const encoder = device.createCommandEncoder();
            batch.encode(encoder, (stage) => {
                const index = names.length * 2;
                names.push(stage);
                return {
                    querySet: query,
                    beginningOfPassWriteIndex: index,
                    endOfPassWriteIndex: index + 1,
                };
            });
            encoder.resolveQuerySet(query, 0, names.length * 2, resolve, 0);
            encoder.copyBufferToBuffer(resolve, 0, read, 0, names.length * 16);
            device.queue.submit([encoder.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const times = new BigUint64Array(read.getMappedRange());
            names.forEach((name, j) => {
                totals[name] = (totals[name] ?? 0) + Number(times[j * 2 + 1]! - times[j * 2]!);
            });
            read.unmap();
        }
        gpuGate?.window("timestamp-profile", "end", count);
        console.log(
            JSON.stringify({
                count,
                stageMicrosecondsPerBatchedStep: Object.fromEntries(
                    Object.entries(totals).map(([k, ns]) => [k, ns / steps / 1000]),
                ),
            }),
        );
        if (batch instanceof HumanoidBatch) {
            const lifecycle = await batch.lifecycle();
            const stride = lifecycle.length / count;
            for (let world = 0; world < count; world++)
                if (lifecycle[world * stride + 2] !== 0)
                    throw new Error(`Contact color/index bound overflow in world ${world}`);
        }
        query.destroy();
        resolve.destroy();
        read.destroy();
        batch.dispose();
        load(`after ${count}`);
    }
    load("end");
    clocks();
    const gpuResult = await gpuGate?.stop();
    invalid ||= gpuResult !== undefined && !gpuResult.valid;
    console.log(
        diagnostic
            ? "DIAGNOSTIC: ungated Mac run, not qualification"
            : `Run ${invalid ? "INVALID" : "valid"}`,
    );
    if (invalid && !diagnostic) process.exitCode = 1;
} finally {
    await gpuGate?.stop();
    device.destroy();
}
