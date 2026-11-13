// The judges a process's holds share: one pool of worker threads (step-oracle.worker.ts, one per core,
// each with an oracle and one lane per scene) here, or one remote judge (step-oracle-judge.ts) reached
// over a pipe, so every hold the process runs, holds and probes alike, is judged on one pool at once.
import { createHash } from "node:crypto";
import { availableParallelism } from "node:os";
import { buildStepOracle, buildStepOracleVfc } from "box3d-oracle/bin/oracle.ts";
import { encodeState, type StepScene } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA } from "./step-oracle";
import { fromWire, toWire, type WorldStepScore, type WorldStepTask } from "./step-oracle-world";

/** A task as a worker or a remote judge takes it: its scene by key, with the scene the first time. */
export interface JudgeRequest {
    id: number;
    sceneKey: string;
    scene?: StepScene;
    cache?: string;
    task: WorldStepTask;
}
type Answer = { score?: WorldStepScore; error?: string };

type Group = {
    key: string;
    tasks: { request: JudgeRequest; scene: StepScene; resolve: (answer: Answer) => void }[];
};

/** Pending requests with one seeded input stay together; idle workers take the next input. */
export class Pool {
    private readonly idle: Worker[];
    private readonly workers: Worker[];
    private readonly waiting: Group[] = [];
    private readonly groups = new Map<string, Group>();
    private readonly owners = new Map<string, Worker>();
    private readonly scenes = new Map<string, StepScene>();
    constructor(size = availableParallelism()) {
        // Both builds once, here, before the workers that use them start.
        buildStepOracle(BOX3D_SHA);
        buildStepOracleVfc(BOX3D_SHA);
        this.workers = Array.from(
            { length: size },
            () => new Worker(new URL("./step-oracle.worker.ts", import.meta.url).href),
        );
        this.idle = [...this.workers];
    }
    async run(request: JudgeRequest): Promise<Answer> {
        if (request.scene) this.scenes.set(request.sceneKey, request.scene);
        const scene = this.scenes.get(request.sceneKey);
        if (!scene) throw new Error(`no scene for key ${request.sceneKey}`);
        const key = createHash("sha256")
            .update(request.sceneKey)
            .update(encodeState(scene, request.task.state))
            .digest("hex");
        let group = this.groups.get(key);
        if (!group) {
            group = { key, tasks: [] };
            this.groups.set(key, group);
            this.waiting.push(group);
        }
        const answer = new Promise<Answer>((resolve) =>
            group.tasks.push({ request, scene, resolve }),
        );
        this.drain();
        return answer;
    }
    private drain() {
        while (this.idle.length && this.waiting.length) {
            const group = this.waiting.shift()!;
            const owner = this.owners.get(group.key);
            const index = owner ? this.idle.indexOf(owner) : -1;
            const worker = index < 0 ? this.idle.pop()! : this.idle.splice(index, 1)[0];
            this.owners.set(group.key, worker);
            void this.serve(worker, group);
        }
    }
    private async serve(worker: Worker, group: Group) {
        while (group.tasks.length) {
            const { request, scene, resolve } = group.tasks.shift()!;
            const answer = await new Promise<Answer>((done) => {
                worker.onmessage = (event: MessageEvent) => done(event.data);
                worker.postMessage({ ...request, scene, lanes: 1 });
            });
            resolve(answer);
        }
        this.groups.delete(group.key);
        this.idle.push(worker);
        this.drain();
    }
    close() {
        for (const worker of this.workers) worker.postMessage({});
    }
}

/** Judges one task of a hold. */
export interface Judge {
    judge(scene: StepScene, task: WorldStepTask, cache?: string): Promise<WorldStepScore>;
    close(): void;
}

const sceneKey = (scene: StepScene) => toWire(scene);

function localJudge(): Judge {
    const pool = new Pool();
    let id = 0;
    return {
        async judge(scene, task, cache) {
            const answer = await pool.run({
                id: id++,
                sceneKey: sceneKey(scene),
                scene,
                cache,
                task,
            });
            if (answer.error) throw new Error(answer.error);
            return answer.score!;
        },
        close: () => pool.close(),
    };
}

function remoteJudge(command: string): Judge {
    const child = Bun.spawn(["sh", "-c", command], {
        stdin: "pipe",
        stdout: "pipe",
        stderr: "inherit",
    });
    const pending = new Map<
        number,
        { resolve: (s: WorldStepScore) => void; reject: (e: Error) => void }
    >();
    const sent = new Set<string>();
    let id = 0;
    (async () => {
        const decoder = new TextDecoder();
        let buffered = "";
        for await (const chunk of child.stdout) {
            buffered += decoder.decode(chunk, { stream: true });
            const lines = buffered.split("\n");
            buffered = lines.pop()!;
            for (const line of lines) {
                const message = fromWire(line) as { id: number } & Answer;
                const waiter = pending.get(message.id)!;
                pending.delete(message.id);
                if (message.error) waiter.reject(new Error(message.error));
                else waiter.resolve(message.score!);
            }
        }
        const exit = await child.exited;
        for (const waiter of pending.values())
            waiter.reject(new Error(`the judge exited (${exit})`));
    })();
    return {
        judge(scene, task, cache) {
            const key = sceneKey(scene);
            const request: JudgeRequest = { id: id++, sceneKey: key, cache, task };
            if (!sent.has(key)) {
                request.scene = scene;
                sent.add(key);
            }
            return new Promise((resolve, reject) => {
                pending.set(request.id, { resolve, reject });
                child.stdin.write(`${toWire(request)}\n`);
                child.stdin.flush();
            });
        },
        close: () => child.stdin.end(),
    };
}

/** One worker on this host, judging one task at a time in the order asked: what the shared judge's
 * parallel pool must equal, every run seeded from its key. */
export function serialJudge(): Judge {
    const pool = new Pool(1);
    let id = 0;
    let queue: Promise<unknown> = Promise.resolve();
    return {
        judge(scene, task, cache) {
            const run = queue.then(async () => {
                const answer = await pool.run({
                    id: id++,
                    sceneKey: sceneKey(scene),
                    scene,
                    cache,
                    task,
                });
                if (answer.error) throw new Error(answer.error);
                return answer.score!;
            });
            queue = run.catch(() => undefined);
            return run;
        },
        close: () => pool.close(),
    };
}

let local: Judge | undefined;
let remote: Judge | undefined;
/** The process's judge: the remote one STEP_ORACLE_JUDGE names, unless `here` asks for this host's. */
export function sharedJudge(here = false): Judge {
    const command = process.env.STEP_ORACLE_JUDGE;
    if (!here && command) return (remote ??= remoteJudge(command));
    return (local ??= localJudge());
}
export function closeJudges() {
    local?.close();
    remote?.close();
    local = remote = undefined;
}
