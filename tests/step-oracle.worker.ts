// A worker thread that judges world-steps (step-oracle-world.ts's judge) for a hold, each with its own
// oracle and lanes, so decoding, bounding and scoring run beside the other workers', not on one thread.
import { openStepOracle, type StepOracle, type StepScene } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA } from "./step-oracle";
import { judge, type WorldStepTask } from "./step-oracle-world";

declare const self: Worker;

let oracle: Promise<StepOracle> | undefined;

self.onmessage = async (event: MessageEvent) => {
    const { id, scene, cache, lanes, task } = event.data as {
        id: number;
        scene: StepScene;
        cache?: string;
        lanes: number;
        task?: WorldStepTask;
    };
    if (!task) {
        (await oracle)?.close();
        process.exit(0);
    }
    try {
        oracle ??= openStepOracle(BOX3D_SHA, scene, undefined, {
            lanes,
            ...(cache ? { cache: `${cache}/spreads` } : {}),
        });
        self.postMessage({ id, score: await judge(await oracle, scene, task, cache) });
    } catch (error) {
        self.postMessage({ id, error: (error as Error).stack ?? String(error) });
    }
};
