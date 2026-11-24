import { afterAll, describe, test } from "bun:test";

/** Split slow stage checks into cases without resetting the rollout or skipping any step. */
export function registerStageReplay(
    title: string,
    skip: boolean,
    frames: number,
    replay: () => AsyncGenerator<number, void>,
    framesPerCase: number,
) {
    const run = replay();
    const stageTest = test.skipIf(skip);
    const register = (label: string, first: number, end: number) => {
        stageTest(
            label,
            async () => {
                for (let step = first; step < end; step++) {
                    const next = await run.next();
                    if (next.done || next.value !== step)
                        throw new Error(`Stage replay did not reach frame ${step}`);
                }
                if (end === frames) {
                    const next = await run.next();
                    if (!next.done) throw new Error("Stage replay did not end");
                }
            },
            120_000,
        );
    };
    if (frames <= framesPerCase) {
        register(title, 0, frames);
        return;
    }
    describe(title, () => {
        afterAll(async () => {
            await run.return(undefined);
        });
        for (let first = 0; first < frames; first += framesPerCase) {
            const end = Math.min(first + framesPerCase, frames);
            register(`frames ${first}–${end - 1}`, first, end);
        }
    });
}
