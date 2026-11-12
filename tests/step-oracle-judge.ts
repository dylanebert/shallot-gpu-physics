// A lane host's judge: reads a scene and world-step tasks as lines on stdin, judges them on one worker
// thread per core of this host (step-oracle.worker.ts, each with its own oracle and one lane), and
// writes each score as a line on stdout, in any order, tagged with its task's id. A hold reaches it
// through a pipe, local or over ssh (STEP_ORACLE_JUDGE), so decoding and scoring share the lanes' host.
import { availableParallelism } from "node:os";
import { buildStepOracle, buildStepOracleVfc } from "box3d-oracle/bin/oracle.ts";
import type { StepScene } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA } from "./step-oracle";
import { fromWire, toWire, type WorldStepTask } from "./step-oracle-world";

const reader = Bun.stdin.stream().getReader();
const decoder = new TextDecoder();
let buffered = "";
async function* lines() {
    for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffered += decoder.decode(value, { stream: true });
        const parts = buffered.split("\n");
        buffered = parts.pop()!;
        yield* parts.filter(Boolean);
    }
}

const input = lines();
const { scene, cache } = fromWire((await input.next()).value as string) as {
    scene: StepScene;
    cache?: string;
};
// Both builds once, here, before the workers that use them start.
buildStepOracle(BOX3D_SHA);
buildStepOracleVfc(BOX3D_SHA);
const workers = Array.from(
    { length: availableParallelism() },
    () => new Worker(new URL("./step-oracle.worker.ts", import.meta.url).href),
);
const idle = [...workers];
const waiting: ((worker: Worker) => void)[] = [];
const take = () =>
    new Promise<Worker>((resolve) => (idle.length ? resolve(idle.pop()!) : waiting.push(resolve)));
const give = (worker: Worker) => (waiting.length ? waiting.shift()!(worker) : idle.push(worker));
const running: Promise<void>[] = [];
for await (const line of input) {
    const { id, task } = fromWire(line) as { id: number; task: WorldStepTask };
    const worker = await take();
    running.push(
        new Promise<void>((resolve) => {
            worker.onmessage = (event: MessageEvent) => {
                process.stdout.write(`${toWire({ id, ...event.data })}\n`);
                give(worker);
                resolve();
            };
            worker.postMessage({ id, scene, cache, lanes: 1, task });
        }),
    );
}
await Promise.all(running);
for (const worker of workers) worker.postMessage({});
