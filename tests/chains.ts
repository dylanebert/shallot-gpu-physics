// The step oracle's three chains, cartpole, ragdoll and humanoid, as one host's per-step digests, so
// that another host's lanes can be held to them bit for bit: `record <file>` writes the native lane's
// digests; `verify <file> [native|nearest]` replays each chain loaded step by step on this host's
// native lane, or on its Verificarlo build rounding to nearest, and names the first step that differs.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import {
    nextState,
    openStepOracle,
    type StepResult,
    type StepScene,
} from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA, cartpoleScene, humanoidScene, ragdollScene } from "./step-oracle";

const CHAINS: [string, StepScene, number][] = [
    ["cartpole", cartpoleScene(), 600],
    ["ragdoll", ragdollScene(), 180],
    ["humanoid", humanoidScene(), 300],
];

// Every bit: -0 is not 0.
const digest = (result: StepResult) =>
    createHash("sha256")
        .update(JSON.stringify(result, (_, v) => (Object.is(v, -0) ? "-0" : v)))
        .digest("hex");

const [mode, file, lane = "native"] = process.argv.slice(2);
if (mode === "record") {
    const out: Record<string, string[]> = {};
    for (const [name, scene, steps] of CHAINS) {
        const oracle = await openStepOracle(BOX3D_SHA, scene);
        try {
            out[name] = (await oracle.rollout(steps)).map(digest);
        } finally {
            oracle.close();
        }
    }
    writeFileSync(file, `${JSON.stringify(out)}\n`);
} else if (mode === "verify") {
    const recorded = JSON.parse(readFileSync(file, "utf8")) as Record<string, string[]>;
    let red = false;
    for (const [name, scene, steps] of CHAINS) {
        const oracle = await openStepOracle(
            BOX3D_SHA,
            scene,
            lane === "nearest" ? { arithmetic: "nearest", sqrt: "nearest" } : undefined,
        );
        try {
            let state = nextState(oracle.initial);
            let differs = -1;
            for (let step = 0; step < steps; step++) {
                const result =
                    lane === "nearest"
                        ? (await oracle.independentRuns(state, 1))[0]
                        : await oracle.step(state);
                if (digest(result) !== recorded[name][step]) {
                    differs = step;
                    break;
                }
                state = nextState(result);
            }
            console.log(
                `${name}: ${steps} steps, ${lane} lane, ${differs < 0 ? "bit-equal" : `first differs at step ${differs}`}`,
            );
            red ||= differs >= 0;
        } finally {
            oracle.close();
        }
    }
    process.exit(red ? 1 : 0);
} else throw new Error("chains.ts record <file> | verify <file> [native|nearest]");
