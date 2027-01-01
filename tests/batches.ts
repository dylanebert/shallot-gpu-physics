// Every CUDA batch behind one shape, so a claim all of them share is one table.
import { ANT_ACTION_COUNT, antRows } from "../src/ant-rows";
import { BERKELEY_HOME, berkeleyRows } from "../src/berkeley-rows";
import { cartpoleRows } from "../src/cartpole-rows";
import {
    CudaAntBatch,
    CudaBerkeleyHumanoidBatch,
    CudaCartpoleBatch,
    CudaGo1Batch,
    CudaHumanoidBatch,
    CudaOp3Batch,
    CudaRagdollBatch,
} from "../src/cuda";
import { GO1_HOME, go1Rows } from "../src/go1-rows";
import { ACTION_COUNT, humanoidRows } from "../src/humanoid-rows";
import { OP3_HOME, op3Rows } from "../src/op3-rows";
import { ragdollRows } from "../src/ragdoll-rows";
import { BODY_FLOATS, rotate, type SceneRows } from "../src/scene";

type Batch = CudaRagdollBatch | CudaCartpoleBatch | CudaHumanoidBatch | CudaAntBatch | CudaGo1Batch;

interface Opened {
    batch: Batch;
    /** The input a world holds until it is rewritten, `inputs` values a world. */
    write(values: Float32Array): void;
}

export interface BatchKind {
    name: string;
    rows: SceneRows;
    inputs: number;
    /** An input near the model's rest, for a uniform draw in [-1, 1). */
    input(i: number, draw: number): number;
    /** Floats of reset state a world takes: none for a batch that restores its template. */
    reset: "bodies" | "planar" | "template";
    pointers: string[];
    /** A width to hold against one world; the largest scene takes the width training uses. */
    wide: number;
    open(worlds: number): Opened;
}

const driven = <B extends Batch>(batch: B, write: (batch: B, values: Float32Array) => void) => ({
    batch,
    write: (values: Float32Array) => write(batch, values),
});
const position = (home: readonly number[]) => ({
    inputs: home.length,
    input: (i: number, draw: number) => home[i] + 0.4 * draw,
    reset: "bodies" as const,
    pointers: ["bodies", "joints", "targets", "resetMask", "resetStates"],
});

export const BATCHES: BatchKind[] = [
    {
        name: "ragdoll",
        rows: ragdollRows(),
        inputs: 0,
        input: () => 0,
        reset: "bodies",
        pointers: ["bodies", "joints", "resetMask", "resetStates"],
        wide: 515,
        open: (worlds) => driven(new CudaRagdollBatch(worlds), () => {}),
    },
    {
        name: "cartpole",
        rows: cartpoleRows(),
        inputs: 1,
        input: (_, draw) => 10 * draw,
        reset: "planar",
        pointers: ["bodies", "joints", "resetMask", "resetStates", "forces"],
        wide: 515,
        open: (worlds) => driven(new CudaCartpoleBatch(worlds), (b, v) => b.setForces(v)),
    },
    {
        name: "humanoid",
        rows: humanoidRows(),
        inputs: ACTION_COUNT,
        input: (_, draw) => 1.2 * draw,
        reset: "template",
        pointers: ["bodies", "joints", "resetMask", "actions"],
        wide: 515,
        open: (worlds) => driven(new CudaHumanoidBatch(worlds), (b, v) => b.setActions(v)),
    },
    {
        name: "Ant",
        rows: antRows(0.585),
        inputs: ANT_ACTION_COUNT,
        input: (_, draw) => 0.05 * draw,
        reset: "bodies",
        pointers: ["bodies", "joints", "resetMask", "resetStates", "actions"],
        wide: 515,
        open: (worlds) => driven(new CudaAntBatch(worlds, 0.585), (b, v) => b.setActions(v)),
    },
    {
        name: "Go1",
        rows: go1Rows(),
        ...position(GO1_HOME),
        wide: 515,
        open: (worlds) => driven(new CudaGo1Batch(worlds), (b, v) => b.setTargets(v)),
    },
    {
        name: "Berkeley",
        rows: berkeleyRows(),
        ...position(BERKELEY_HOME),
        wide: 515,
        open: (worlds) => driven(new CudaBerkeleyHumanoidBatch(worlds), (b, v) => b.setTargets(v)),
    },
    {
        name: "OP3",
        rows: op3Rows(1.83),
        ...position(OP3_HOME),
        wide: 8192,
        open: (worlds) => driven(new CudaOp3Batch(worlds, 1.83), (b, v) => b.setTargets(v)),
    },
];

export function random(seed: number) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 2 ** 31 - 1;
    };
}

export const draws = (kind: BatchKind, worlds: number, draw: () => number) =>
    Float32Array.from({ length: worlds * kind.inputs }, (_, i) =>
        kind.input(i % kind.inputs, draw()),
    );

/** Each world's own reset state: the template's pose moved, half of them off the ground, and velocities. */
export function resetStates(kind: BatchKind, worlds: number, draw: () => number): Float32Array {
    if (kind.reset === "template") return new Float32Array();
    if (kind.reset === "planar")
        return Float32Array.from({ length: 4 * worlds }, () => 0.2 * draw());
    const { bodies, bodyCount } = kind.rows;
    return Float32Array.from(
        Array.from({ length: worlds }, () => {
            const shift = [0.1 * draw(), draw() > 0 ? 1.5 : 0.01, 0.1 * draw()];
            return Array.from({ length: bodyCount - 1 }, (_, i) => {
                const row = bodies.subarray((i + 1) * BODY_FLOATS, (i + 2) * BODY_FLOATS);
                return [
                    ...shift.map((x, k) => row[60 + k] + x),
                    0,
                    ...row.subarray(4, 8),
                    ...[0.2 * draw(), 0.2 * draw(), 0.2 * draw(), 0],
                    ...[0.2 * draw(), 0.2 * draw(), 0.2 * draw(), 0],
                ];
            }).flat();
        }).flat(),
    );
}

/** What a reset state says each dynamic body holds, as [row offset, value] pairs. */
export function resetBody(kind: BatchKind, states: Float32Array, world: number, body: number) {
    const row = kind.rows.bodies.subarray(body * BODY_FLOATS, (body + 1) * BODY_FLOATS);
    const lanes = (offset: number, values: ArrayLike<number>) =>
        Array.from(values, (v, k): [number, number] => [offset + k, v]);
    if (kind.reset === "template")
        return [...lanes(0, row.subarray(0, 3)), ...lanes(4, row.subarray(4, 16))];
    if (kind.reset === "planar") {
        const [x, angle, speed, omega] = states.subarray(4 * world, 4 * world + 4);
        // The cart rides at 1 m and the pole's center is half a meter up it.
        const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
        const p = body === 1 ? [x, 1, 0] : [x - 0.5 * sin, 1 + 0.5 * cos, 0];
        return [
            ...lanes(0, p),
            ...lanes(60, p),
            ...lanes(4, [0, 0, body === 1 ? 0 : Math.sin(angle / 2)]),
            ...lanes(7, [body === 1 ? 1 : Math.cos(angle / 2)]),
            ...lanes(
                8,
                body === 1 ? [speed, 0, 0] : [speed - 0.5 * cos * omega, -0.5 * sin * omega, 0],
            ),
            ...lanes(12, [0, 0, body === 1 ? 0 : omega]),
        ];
    }
    const o = (world * (kind.rows.bodyCount - 1) + body - 1) * 16;
    const state = states.subarray(o, o + 16);
    const center = rotate(Array.from(state.subarray(4, 8)), row.subarray(52, 55));
    return [
        ...lanes(
            0,
            center.map((c, k) => state[k] + c),
        ),
        ...lanes(60, state.subarray(0, 3)),
        ...lanes(4, state.subarray(4, 8)),
        ...lanes(8, state.subarray(8, 11)),
        ...lanes(12, state.subarray(12, 15)),
    ];
}
