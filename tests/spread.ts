// The port against upstream's randomly rounded runs at one humanoid world-step, quantity by quantity
// (bun --preload ./tests/preload.ts tests/spread.ts <step> <contact ids...>): the full schedule run on
// the GPU to the step, then at world 0 every touching contact's anchor errors against upstream's
// round-to-nearest step, largest first, and for bodies 2, 12 and 13 and the named contacts the port's
// error beside the distribution of the runs' own (MCA_RUNS from the same state). Needs the GPU, the
// native lane and a Verificarlo build (VERIFICARLO_PREFIX).
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import type { StepResult } from "box3d-oracle/bin/step.ts";
import { ACTION_COUNT, HumanoidBatch } from "../src";
import { humanoidRows } from "../src/humanoid";
import { BOX3D_SHA, humanoidScene, openStepOracle, portResult, portState } from "./step-oracle";

const step = Number(process.argv[2]);
const ids = process.argv.slice(3).map(Number);
const WORLDS = 4;
const rows = humanoidRows();
const actions = (s: number, w: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((s - 1) / 20) + (w % 2 === 0 ? 0 : 3 + m)) % 2 === 0 ? 1 : -1,
    );
const app = await openGpuApp({ defaults: false, plugins: [{ name: "spread", gpu: {} }] });
const gpu = app.world.gpu.device;
const oracle = await openStepOracle(BOX3D_SHA, humanoidScene());
const batch = new HumanoidBatch(gpu, WORLDS);
let previous = oracle.initial;
let state = portState(rows, await batch.rows(), 0, 0, previous);
for (let s = 1; ; s++) {
    gpu.queue.writeBuffer(
        batch.actions,
        0,
        Float32Array.from(
            { length: WORLDS * ACTION_COUNT },
            (_, i) => actions(s, Math.floor(i / ACTION_COUNT))[i % ACTION_COUNT],
        ),
    );
    const encoder = gpu.createCommandEncoder();
    batch.encodeActions(encoder);
    gpu.queue.submit([encoder.finish()]);
    state = portState(rows, await batch.rows(), 0, 0, previous);
    if (s === step) break;
    batch.step();
    previous = await oracle.step(state);
}
const native = await oracle.step(state);
batch.step();
const port = portResult(rows, await batch.rows(), 0).result;
const norm = (v: readonly number[]) => Math.hypot(...v);
const difference = (a: readonly number[], b: readonly number[]) => norm(a.map((x, k) => x - b[k]));
const anchors = native.contacts
    .flatMap((c) => {
        const pm = port.contacts.find((d) => d.id === c.id)?.manifold;
        if (!c.manifold || !pm) return [];
        return c.manifold.points.flatMap((p, k) =>
            (["anchorA", "anchorB"] as const).map((side) => ({
                id: c.id,
                point: k,
                side,
                error: difference(pm.points[k][side], p[side]),
            })),
        );
    })
    .sort((a, b) => b.error - a.error);
console.log(JSON.stringify({ step, worstAnchors: anchors.slice(0, 6) }));
const runs = await oracle.randomlyRounded(state);
const point = (r: StepResult, id: number) =>
    r.contacts.find((c) => c.id === id)?.manifold?.points[0];
const picks: [string, (r: StepResult) => readonly number[] | undefined][] = [
    ...[2, 12, 13].map(
        (b) =>
            [`body ${b} angular velocity`, (r: StepResult) => r.bodies[b].angularVelocity] as [
                string,
                (r: StepResult) => readonly number[],
            ],
    ),
    ...ids.flatMap((id): [string, (r: StepResult) => readonly number[] | undefined][] => [
        [`contact ${id} normal`, (r) => r.contacts.find((c) => c.id === id)?.manifold?.normal],
        [`contact ${id} anchor A`, (r) => point(r, id)?.anchorA],
        [`contact ${id} anchor B`, (r) => point(r, id)?.anchorB],
    ]),
];
for (const [name, get] of picks) {
    const n = get(native),
        p = get(port);
    if (!n || !p) continue;
    const portError = difference(p, n);
    const errors = runs
        .map(get)
        .filter((v) => v !== undefined)
        .map((v) => difference(v, n))
        .sort((a, b) => a - b);
    console.log(
        JSON.stringify({
            name,
            portError,
            runs: errors.length,
            median: errors[errors.length >> 1],
            p99: errors[Math.floor(0.99 * (errors.length - 1))],
            max: errors.at(-1),
            runsAtOrAbovePort: errors.filter((e) => e >= portError).length,
        }),
    );
}
oracle.close();
app.dispose();
process.exit(0);
