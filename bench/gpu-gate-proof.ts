import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { HumanoidBatch } from "../src";
import { GpuLoadGate } from "./gpu-load";

// Live gate validation, not a throughput measurement or one of the fixed four runs.
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice();
const batch = new HumanoidBatch(device, 2048);
device.queue.writeBuffer(batch.actions, 0, new Float32Array(2048 * 21).fill(0.25));
async function load(seconds: number) {
    const until = performance.now() + seconds * 1000;
    do {
        for (let step = 0; step < 16; step++) {
            const encoder = device.createCommandEncoder();
            batch.encode(encoder);
            device.queue.submit([encoder.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
    } while (performance.now() < until);
}
if (process.argv.includes("--client")) {
    await load(12);
} else {
    const samples: { pid: number; sm: number; foreignViolation: boolean }[] = [];
    const gate = new GpuLoadGate(process.pid, (value) => {
        console.log(JSON.stringify(value));
        if ((value as { label: string }).label === "gpu-load")
            samples.push(value as (typeof samples)[number]);
    });
    await gate.start();
    const red = process.argv.includes("--compete");
    const competitor = red
        ? Bun.spawn([process.execPath, import.meta.path, "--client"], {
              stdout: "ignore",
              stderr: "inherit",
          })
        : undefined;
    console.log(
        JSON.stringify({
            label: "gpu-proof-client",
            benchPid: process.pid,
            competitorPid: competitor?.pid,
            expected: red ? "invalid" : "valid",
        }),
    );
    await load(12);
    if (competitor && (await competitor.exited) !== 0) throw new Error("Competing client failed");
    const result = await gate.stop();
    const ownActive = samples.some((s) => s.pid === process.pid && s.sm > 5);
    const competitorCaught = samples.some((s) => s.pid === competitor?.pid && s.foreignViolation);
    console.log(
        JSON.stringify({
            label: "gpu-proof-result",
            expected: red ? "invalid" : "valid",
            result,
            ownActive,
            competitorCaught,
        }),
    );
    if (
        result.errors.length ||
        !ownActive ||
        (red ? result.valid || !competitorCaught : !result.valid)
    )
        throw new Error("Live GPU gate proof failed");
}
batch.dispose();
device.destroy();
