// A worker thread that judges world-steps (step-oracle-world.ts's judge) for any hold, with an oracle
// and one lane per scene and cache, so decoding, bounding and scoring run beside the other workers'.
import { openStepOracle, type StepOracle, type StepScene } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA } from "./step-oracle";
import { RunReuse } from "./step-oracle-runs";
import { judge, type WorldStepTask } from "./step-oracle-world";

declare const self: Worker;

const oracles = new Map<string, Promise<StepOracle>>();
const runs = new RunReuse();

self.onmessage = async (event: MessageEvent) => {
    const { sceneKey, scene, cache, lanes, task } = event.data as {
        sceneKey: string;
        scene: StepScene;
        cache?: string;
        lanes: number;
        task?: WorldStepTask;
    };
    if (!task) {
        for (const oracle of oracles.values()) (await oracle).close();
        process.exit(0);
    }
    try {
        const key = `${sceneKey}\n${cache ?? ""}`;
        let oracle = oracles.get(key);
        if (!oracle)
            oracles.set(
                key,
                (oracle = openStepOracle(BOX3D_SHA, scene, undefined, {
                    lanes,
                    ...(cache ? { cache: `${cache}/spreads` } : {}),
                }).then((opened) => {
                    opened.independentRuns = runs.wrap(opened, scene);
                    const spreadOf = opened.stepWithSpread.bind(opened);
                    opened.stepWithSpread = async (state, k) => {
                        const spread = await spreadOf(state, k);
                        // Every candidate scored against this spread uses the same all-runs bounds.
                        let all: ReturnType<typeof spread.all> | undefined;
                        return { ...spread, all: () => (all ??= spread.all()) };
                    };
                    return opened;
                })),
            );
        self.postMessage({ score: await judge(await oracle, scene, task, cache) });
    } catch (error) {
        self.postMessage({ error: (error as Error).stack ?? String(error) });
    }
};
