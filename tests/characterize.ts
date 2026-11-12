// Characterizes a hold's red world-steps (bun --preload ./tests/preload.ts tests/characterize.ts <steps...>): the humanoid's
// full schedule run on the GPU to each step, then at world 0 of each (a) the port's largest ratio against
// a fresh, independent null ensemble of NULL_RUNS at that world-step alone, (b) the hooked decisions near
// their thresholds, and (c) the port and upstream compared after every stage of the step, body 12's
// angular velocity and every body's, and, at the first stage they part, upstream's stage fed the
// port's bodies before it. Needs the GPU, the native lane and a Verificarlo build (VERIFICARLO_PREFIX).
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { familyQuantile, type StageBody, type StepState } from "box3d-oracle/bin/step.ts";
import { ACTION_COUNT, HumanoidBatch } from "../src";
import { humanoidRows } from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";
import {
    BOX3D_SHA,
    compareResults,
    humanoidScene,
    openStepOracle,
    portResult,
    portState,
    quantitiesPerStep,
} from "./step-oracle";
import { largest, NULL_RUNS, score, upstream } from "./step-oracle-world";

const targets = process.argv.slice(2).map(Number);
const STAGES = ["velocities", "warm", "solve", "positions", "relax"] as const;
const WORLDS = 4;
const BODY = 12;
const rows = humanoidRows();
const scene = humanoidScene();
const actions = (step: number, world: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((step - 1) / 20) + (world % 2 === 0 ? 0 : 3 + m)) % 2 === 0 ? 1 : -1,
    );
const app = await openGpuApp({ defaults: false, plugins: [{ name: "characterize", gpu: {} }] });
const gpu = app.world.gpu.device;
const oracle = await openStepOracle(BOX3D_SHA, scene);

/** A fresh batch stepped up to `last`, the native lane carrying world 0's next state's caches; the
 * rows and states before step `last`, which is not yet stepped. */
async function runTo(last: number) {
    const batch = new HumanoidBatch(gpu, WORLDS);
    let previous = Array.from({ length: WORLDS }, () => oracle.initial);
    for (let step = 1; ; step++) {
        gpu.queue.writeBuffer(
            batch.actions,
            0,
            Float32Array.from(
                { length: WORLDS * ACTION_COUNT },
                (_, i) => actions(step, Math.floor(i / ACTION_COUNT))[i % ACTION_COUNT],
            ),
        );
        const encoder = gpu.createCommandEncoder();
        batch.encodeActions(encoder);
        gpu.queue.submit([encoder.finish()]);
        const before = await batch.rows();
        const states = Array.from({ length: WORLDS }, (_, w) =>
            portState(rows, before, w, 0, previous[w]),
        );
        if (step === last) return { batch, before, states };
        batch.step();
        // Only world 0 is characterized; the other worlds' states read no cache from upstream.
        previous = [await oracle.step(states[0]), ...previous.slice(1)];
    }
}

const k = familyQuantile(quantitiesPerStep(rows, (await runTo(1)).before) * 1500 * WORLDS);
const angular = (b: StageBody | { angularVelocity: number[] }) => b.angularVelocity;
const distance = (a: ArrayLike<number>, b: ArrayLike<number>) =>
    Math.hypot(...Array.from(b, (x, i) => a[i] - x));
for (const step of targets) {
    const { batch, states } = await runTo(step);
    const state: StepState = states[0];
    batch.step();
    const after = await batch.rows();
    const { meta, result: port } = portResult(rows, after, 0);
    // (a) The port's score against upstream's spread, and a fresh null ensemble's maxima at this step.
    const first = await oracle.stepWithSpread(state, k);
    const up = upstream(oracle, state, first, k);
    const scored = await score((r, e, s, d) => compareResults(meta, port, r, e, s, d), up, k);
    const stands = await oracle.independentRuns(state, NULL_RUNS, "characterize");
    const maxima: number[] = [];
    for (const stand of stands) {
        const n = await score((r, e, s, d) => compareResults(meta, stand, r, e, s, d), up, k);
        maxima.push(typeof n === "string" ? Infinity : largest(n.errors));
    }
    maxima.sort((a, b) => a - b);
    const portRatio = typeof scored === "string" ? Infinity : largest(scored.errors);
    const worst =
        typeof scored === "string"
            ? scored
            : Object.entries(scored.errors)
                  .sort((x, y) => y[1] - x[1])
                  .slice(0, 3)
                  .map(([name, e]) => `${name} ${e.toFixed(2)} at ${scored.derived.worst[name]}`);
    // (b) Hooked decisions near their thresholds.
    const decisions = {
        illConditioned: first.result.illConditioned,
        near: first.result.near,
        unstable: first.unstable,
    };
    // (c) After every stage, the port against upstream, from the same pre-step rows.
    const stages: {
        substep: number;
        stage: (typeof STAGES)[number];
        body12: number;
        worstBody: { body: number; error: number };
        port: (i: number) => StageBody;
        upper: { bodies: (StageBody | null)[] };
    }[] = [];
    for (let substep = 0; substep < 4; substep++)
        for (const stage of STAGES) {
            const replay = await runTo(step);
            const encoder = gpu.createCommandEncoder();
            replay.batch.encode(encoder, undefined, { substep, stage });
            gpu.queue.submit([encoder.finish()]);
            const bodies = new Float32Array((await replay.batch.rows()).bodies.buffer);
            const upper = (await oracle.step({ ...state, stop: { substep, stage } })).stage!;
            const at = (i: number) => bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
            const portBody = (i: number): StageBody => ({
                linearVelocity: Array.from(at(i).subarray(8, 11)) as StageBody["linearVelocity"],
                angularVelocity: Array.from(at(i).subarray(12, 15)) as StageBody["angularVelocity"],
                deltaPosition: Array.from(at(i).subarray(16, 19)) as StageBody["deltaPosition"],
                deltaRotation: Array.from(at(i).subarray(20, 24)) as StageBody["deltaRotation"],
            });
            let worstBody = { body: -1, error: 0 };
            upper.bodies.forEach((b, i) => {
                if (!b) return;
                const e = distance(angular(portBody(i)), angular(b));
                if (e > worstBody.error) worstBody = { body: i, error: e };
            });
            stages.push({
                substep,
                stage,
                body12: distance(angular(portBody(BODY)), angular(upper.bodies[BODY]!)),
                worstBody,
                port: portBody,
                upper,
            });
            replay.batch.dispose();
        }
    // The first stage where body 12 parts by more than ten times its departure before it; upstream's
    // stage fed the port's bodies after the stage before (its contacts upstream's own).
    const part = stages.findIndex(
        (s, i) => i > 0 && s.body12 > 10 * Math.max(stages[i - 1].body12, 1e-7),
    );
    let injected: Record<string, unknown> | undefined;
    if (part > 0) {
        const { substep, stage } = stages[part];
        const prior = stages[part - 1];
        const bodies = prior.upper.bodies.flatMap((b, i) =>
            b ? [{ index: i, ...prior.port(i) }] : [],
        );
        const colors = [
            ...new Set([
                ...first.result.joints.map((j) => j.color),
                ...first.result.contacts
                    .filter((c) => c.touching && c.color >= 0)
                    .map((c) => c.color),
            ]),
        ].sort((a, b) => a - b);
        for (const color of stage === "velocities" || stage === "positions" ? [-1] : colors) {
            const fed = (
                await oracle.step({
                    ...state,
                    stop: { substep, stage },
                    inject: { substep, stage, color, bodies, contacts: [] },
                })
            ).stage!;
            const unfed = stages[part].upper;
            if (JSON.stringify(fed.bodies) === JSON.stringify(unfed.bodies)) continue;
            injected = {
                substep,
                stage,
                color,
                body12: {
                    fedAgainstPort: distance(
                        angular(fed.bodies[BODY]!),
                        angular(stages[part].port(BODY)),
                    ),
                    unfedAgainstPort: stages[part].body12,
                },
            };
            break;
        }
        injected ??= { substep, stage, note: "no color's injection changed upstream's stage" };
    }
    console.log(
        JSON.stringify({
            step,
            world: 0,
            k,
            portRatio,
            worst,
            freshNulls: {
                runs: maxima.length,
                max: maxima.at(-1),
                p99: maxima[Math.floor(0.99 * (maxima.length - 1))],
                median: maxima[maxima.length >> 1],
                above: maxima.filter((m) => m >= portRatio).length,
            },
            decisions,
            stages: stages.map(({ substep, stage, body12, worstBody }) => ({
                substep,
                stage,
                body12,
                worstBody,
            })),
            part: part > 0 ? `${stages[part].stage} of substep ${stages[part].substep}` : "none",
            injected,
        }),
    );
    batch.dispose();
}
oracle.close();
app.dispose();
process.exit(0);
