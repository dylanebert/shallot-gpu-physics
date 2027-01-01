import type { StepOracle, StepResult, StepScene, StepState } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA, openStepOracle } from "./step-oracle";

/** Native Box3D in several processes. A stage replay asks for every stop of a step at once, since each
 * stop is its own run from the step's input and the device waits on them otherwise. */
export async function openStageOracle(scene: StepScene, processes = 4) {
    const lanes: StepOracle[] = await Promise.all(
        Array.from({ length: processes }, () =>
            openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 }),
        ),
    );
    let next = 0;
    const step = (state: StepState): Promise<StepResult> => {
        const result = lanes[next++ % processes].step(state);
        // A test that fails first leaves the rest unread.
        result.catch(() => {});
        return result;
    };
    return {
        initial: lanes[0].initial,
        step,
        /** The step stopped at each of its stages, in order, then the whole of it. */
        replay: (state: StepState, stops: NonNullable<StepState["stop"]>[]) => ({
            stages: stops.map((stop) => step({ ...state, stop })),
            whole: step(state),
        }),
        close: () => {
            for (const lane of lanes) lane.close();
        },
    };
}
