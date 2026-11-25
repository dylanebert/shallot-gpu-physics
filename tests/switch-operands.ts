import type { StepResult, StepState } from "box3d-oracle/bin/step.ts";
import type { BatchRows } from "../src/batch";
import { CONTACT_FLOATS } from "../src/contacts";
import { JOINT_FLOATS, type SceneRows } from "../src/scene";
import { occurrence } from "./speculative-switches";
import { portFeatureId } from "./step-oracle";

export function* switchOperands(
    rows: SceneRows,
    snapshot: BatchRows,
    native: StepResult,
    stop: NonNullable<StepState["stop"]>,
    label: string,
) {
    if (stop.stage !== "solve" && stop.stage !== "relax") return;
    const words = snapshot.contacts;
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const jointWords = snapshot.joints;
    const joints = new Float32Array(jointWords.buffer, jointWords.byteOffset, jointWords.length);
    const margins = new Map<string, number>();
    for (let o = 0; o < words.length; o += CONTACT_FLOATS) {
        if (!(words[o + 6] & 2) || words[o + 2] === 23) continue;
        for (let p = o + 52; p < o + 52 + 16 * words[o + 3]; p += 16) {
            const feature = portFeatureId(rows, words[o + 4], words[o + 5], floats[p + 13]);
            margins.set(`${words[o + 7]}:${feature}`, floats[p + 15]);
        }
    }
    const stage = stop.stage === "solve" ? 1 : 2;
    for (const d of native.decisions) {
        if (d.substep !== stop.substep + 1 || d.stage !== stage) continue;
        const margin =
            d.kind === "separation"
                ? margins.get(`${d.id}:${d.point}`)
                : d.kind === "revolute-lower"
                  ? joints[d.id * JOINT_FLOATS + 74]
                  : d.kind === "revolute-upper"
                    ? joints[d.id * JOINT_FLOATS + 75]
                    : null;
        if (margin === null) continue;
        if (margin === undefined || !Number.isFinite(margin))
            throw new Error(`${label}: missing operand ${occurrence(d)}`);
        yield { d, margin };
    }
}
