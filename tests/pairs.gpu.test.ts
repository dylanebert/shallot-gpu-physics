// One pair of shapes at a time against native Box3D, each step from the port's own state: what the
// shipped scenes' schedules reach by chance, or never.
import { test as bunTest, expect } from "bun:test";
import type { StepScene, StepShapeDef } from "box3d-oracle/bin/step.ts";
import { NO_ID } from "../src/broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { axisAngle, invert } from "../src/humanoid-rows";
import { BODY_FLOATS, type SceneRows, writeLocalInertiaMatrix } from "../src/scene";
import {
    BOX3D_SHA,
    compareResults,
    type Errors,
    openStepOracle,
    portResult,
    portState,
} from "./step-oracle";

const test = bunTest.skipIf(!cudaAvailable());
type V3 = [number, number, number];
type Q4 = [number, number, number, number];
type Shape =
    | { kind: "sphere"; center: V3; radius: number }
    | { kind: "capsule"; center1: V3; center2: V3; radius: number }
    | { kind: "box"; halfExtents: V3 };
interface Body {
    shape: Shape | Shape[];
    at: V3;
    turn?: Q4;
    velocity?: V3;
    spin?: V3;
    fixed?: boolean;
}
interface Pair {
    a: Body;
    b: Body;
    friction?: number;
    rolling?: number;
    gravity?: number;
    /** What the run must reach: the most points in one manifold. */
    points: number;
}

const ball = (radius = 0.3): Shape => ({ kind: "sphere", center: [0, 0, 0], radius });
const rod = (half = 0.5, radius = 0.2): Shape => ({
    kind: "capsule",
    center1: [-half, 0, 0],
    center2: [half, 0, 0],
    radius,
});
const block = (x = 0.5, y = 0.4, z = 0.3): Shape => ({ kind: "box", halfExtents: [x, y, z] });
const floor: Body = { shape: { kind: "box", halfExtents: [5, 1, 5] }, at: [0, -1, 0], fixed: true };
const shapesOf = ({ shape }: Body) => [shape].flat();
const still = (shape: Shape): Body => ({ shape, at: [0, 0, 0] });
const X: V3 = [1, 0, 0],
    Y: V3 = [0, 1, 0],
    Z: V3 = [0, 0, 1];

const pairs: Record<string, Pair> = {
    "a ball falls": {
        a: floor,
        b: { shape: ball(), at: [0, 0.35, 0], velocity: [0.5, -4, 0] },
        friction: 0.6,
        points: 1,
    },
    "a ball rolls to rest": {
        a: floor,
        b: { shape: ball(), at: [0, 0.3, 0], velocity: [1, 0, 0.3], spin: [1, 2, -3] },
        friction: 0.6,
        rolling: 0.05,
        points: 1,
    },
    "a rod slides and spins": {
        a: floor,
        b: { shape: rod(), at: [0, 0.2, 0], velocity: [1, 0, 2], spin: [0, 3, 0] },
        friction: 0.3,
        rolling: 0.02,
        points: 2,
    },
    "a block slides and spins": {
        a: floor,
        b: { shape: block(), at: [0, 0.4, 0], velocity: [2, 0, 1], spin: [0, 4, 0] },
        friction: 0.3,
        points: 4,
    },
    "a block lands on a corner": {
        a: floor,
        b: {
            shape: block(),
            at: [0, 0.68, 0],
            turn: axisAngle([1, 0.3, 1], 0.9),
            velocity: [0, -2, 0],
        },
        friction: 0.6,
        points: 4,
    },
    "two blocks meet edge to edge": {
        a: { ...still(block(0.5, 0.5, 0.5)), turn: axisAngle(X, Math.PI / 4) },
        b: {
            shape: block(0.5, 0.5, 0.5),
            at: [0.05, 1.38, 0.02],
            turn: axisAngle(Z, Math.PI / 4),
            velocity: [0, -1, 0],
        },
        friction: 0.5,
        points: 1,
    },
    "two balls touch": {
        a: still(ball()),
        b: { shape: ball(0.2), at: [0.3, 0.37, 0], velocity: [0, -1, 0] },
        friction: 0.5,
        points: 1,
    },
    "two balls share a center": { a: still(ball()), b: still(ball(0.2)), points: 1 },
    "a ball is deep in a block": {
        a: still(block()),
        b: { shape: ball(0.1), at: [0.1, 0.05, 0.22] },
        points: 1,
    },
    "a ball meets a block's corner": {
        a: still(block()),
        b: { shape: ball(0.2), at: [0.6, 0.5, 0.4], velocity: [-1, -1, -1] },
        friction: 0.5,
        points: 1,
    },
    "a ball meets a rod's side": {
        a: still(rod()),
        b: { shape: ball(), at: [0.2, 0.48, 0], velocity: [0, -1, 0] },
        friction: 0.5,
        points: 1,
    },
    "a ball meets a rod's end": {
        a: still(rod()),
        b: { shape: ball(), at: [0.85, 0.3, 0], velocity: [-1, 0, 0] },
        points: 1,
    },
    "two rods lie along each other": {
        a: still(rod()),
        b: { shape: rod(0.3), at: [0.4, 0.39, 0], velocity: [0, -1, 0] },
        friction: 0.5,
        points: 2,
    },
    "two rods cross": {
        a: still(rod()),
        b: { shape: rod(), at: [0.1, 0.39, 0.1], turn: axisAngle(Y, 1.2), velocity: [0, -1, 0] },
        friction: 0.5,
        points: 1,
    },
    ...Object.fromEntries(
        [-0.9, 0.9].flatMap((side) =>
            [-1, 1].map((end): [string, Pair] => [
                `a rod's ${end < 0 ? "first" : "second"} end meets another's ${side < 0 ? "first" : "second"} end`,
                {
                    a: still(rod()),
                    b: {
                        shape: rod(),
                        at: [side * 0.3, 0.35 + 0.5 * Math.sin(0.8), 0.05],
                        turn: axisAngle(Z, -end * 0.8),
                        velocity: [0, -1, 0],
                    },
                    points: 1,
                },
            ]),
        ),
    ),
    "a rod lies on a block": {
        a: still(block()),
        b: { shape: rod(0.3), at: [0.1, 0.59, 0], velocity: [0, -1, 0] },
        friction: 0.5,
        points: 2,
    },
    "a rod pierces a block": {
        a: still(block()),
        b: { shape: rod(0.6, 0.05), at: [0.1, 0.1, 0.25], turn: axisAngle(Y, 0.5) },
        points: 2,
    },
    // A ground contact takes a color of its own from 22 down to 1, and the rest overflow.
    "a body stands on 24 feet": {
        a: floor,
        b: {
            shape: Array.from({ length: 24 }, (_, i) => ({
                kind: "sphere",
                center: [0.5 * Math.cos(i), 0, 0.5 * Math.sin(i)],
                radius: 0.1,
            })),
            at: [0, 0.1, 0],
            velocity: [0.3, 0, 0],
        },
        friction: 0.5,
        points: 1,
    },
    "a body is thrown past the speed limit": {
        a: floor,
        b: { shape: ball(), at: [0, 3, 0], velocity: [300, 400, 0] },
        points: 0,
    },
};

const fatMargin = (shape: Shape) => {
    const extent =
        shape.kind === "sphere"
            ? shape.radius
            : shape.kind === "capsule"
              ? shape.center2[0] + shape.radius
              : Math.hypot(...shape.halfExtents);
    return Math.min(0.05, 0.125 * extent);
};

/** One pair as native Box3D's scene and as the port's rows, with Box3D's own masses. */
async function open(pair: Pair, stepsPerFrame: number, subStepCount: number) {
    const { friction = 0, rolling = 0, gravity = -10 } = pair;
    const bodies = [pair.a, pair.b];
    const scene: StepScene = {
        world: { gravity: [0, gravity, 0], timeStep: 1 / 60 / stepsPerFrame, subStepCount },
        bodies: bodies.map(({ at, turn = [0, 0, 0, 1], fixed }) => ({
            type: fixed ? "static" : "dynamic",
            position: at,
            rotation: turn,
        })),
        shapes: bodies.flatMap((b, body) =>
            shapesOf(b).map((shape) => ({
                body,
                ...shape,
                density: 10,
                friction,
                rollingResistance: rolling,
            })),
        ) as StepShapeDef[],
        joints: [],
    };
    const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
    const rows = new Float32Array(2 * BODY_FLOATS);
    for (const [i, { velocity = [0, 0, 0], spin = [0, 0, 0] }] of bodies.entries()) {
        const o = i * BODY_FLOATS;
        const { origin, center, rotation } = oracle.initial.bodies[i];
        const { invMass, localCenter, invInertiaLocal } = oracle.mass[i];
        rows.set([...center, 0, ...rotation, ...velocity, 0, ...spin], o);
        rows[o + 23] = 1;
        rows[o + 24] = invMass;
        for (const [c, column] of invInertiaLocal.entries()) rows.set(column, o + 40 + 4 * c);
        if (invMass) writeLocalInertiaMatrix(rows, o, invert(invInertiaLocal));
        rows.set(localCenter, o + 52);
        rows.set(origin, o + 60);
    }
    const all = bodies.flatMap((b, body) =>
        shapesOf(b).map((shape) => ({ shape, body, fixed: b.fixed })),
    );
    const shapes = new Float32Array(all.length * SHAPE_FLOATS);
    const ids = new Uint32Array(shapes.buffer);
    for (const [i, { shape, body, fixed }] of all.entries()) {
        const s = i * SHAPE_FLOATS;
        ids.set([body, SHAPE_KIND[shape.kind]], s);
        if (shape.kind === "box") shapes.set(shape.halfExtents, s + 8);
        else if (shape.kind === "sphere")
            shapes.set([...shape.center, shape.radius, ...shape.center], s + 4);
        else shapes.set([...shape.center1, shape.radius, ...shape.center2], s + 4);
        shapes[s + 11] = fixed ? 0 : fatMargin(shape);
    }
    const touching = all.flatMap(({ body: a }, i) =>
        all.flatMap(({ body: b }, j) => (a < b ? [[a, b, i, j]] : [])),
    );
    const contacts = new Uint32Array(touching.length * CONTACT_FLOATS);
    // Box3D scales rolling resistance by the larger rolling radius: a hull's is a quarter of its inner one.
    const radius = (shape: Shape) =>
        shape.kind === "box" ? 0.25 * Math.min(...shape.halfExtents) : shape.radius;
    for (const [n, [a, b, i, j]] of touching.entries()) {
        contacts.set([a, b, NO_ID, 0, i, j], n * CONTACT_FLOATS);
        new Float32Array(contacts.buffer).set(
            [friction, rolling * Math.max(radius(all[i].shape), radius(all[j].shape))],
            n * CONTACT_FLOATS + 8,
        );
    }
    const port: SceneRows = {
        stepsPerFrame,
        subStepCount,
        gravity: [0, gravity, 0],
        bodyCount: 2,
        jointCount: 0,
        colors: Array.from({ length: 23 }, (_, i) => i),
        bodies: rows,
        joints: new Float32Array(),
        contacts,
        shapes,
        contactColors: [],
        dynamicContacts: true,
    };
    return { oracle, port, batch: new CudaRagdollBatch(1, port) };
}

// The step compiles its default timing in and reads any other, as the race bodies' and Ant's.
for (const [timing, stepsPerFrame, subSteps] of [
    ["60 Hz", 1, 4],
    ["240 Hz", 4, 4],
    ["16 substeps", 1, 16],
] as const)
    test(`pairs of shapes at ${timing} step as native Box3D does`, async () => {
        const failures: string[] = [];
        for (const [name, pair] of Object.entries(pairs)) {
            const { oracle, port, batch } = await open(pair, stepsPerFrame, subSteps);
            try {
                let previous = oracle.initial;
                let points = 0;
                for (let step = 1; step <= 24; step++) {
                    const state = portState(port, batch.rows(), 0, 0, previous);
                    batch.stepPhysics();
                    previous = await oracle.step(state);
                    const { meta, result } = portResult(port, batch.rows(), 0);
                    const errors: Errors = {};
                    try {
                        compareResults(meta, result, previous, errors);
                    } catch (error) {
                        failures.push(`${name}, step ${step}: ${(error as Error).message}`);
                        break;
                    }
                    const worst = Object.entries(errors).sort((x, y) => y[1] - x[1])[0];
                    // Each error is over 1e-4, relative above one; a whole step is held to 1e-3.
                    if (worst?.[1] > 10) {
                        failures.push(`${name}, step ${step}: ${worst.join(" ")}`);
                        break;
                    }
                    points = Math.max(
                        points,
                        ...previous.contacts.map((c) => c.manifold?.points.length ?? 0),
                    );
                }
                if (points !== pair.points) failures.push(`${name}: reached ${points} points`);
            } finally {
                batch.dispose();
                oracle.close();
            }
        }
        expect(failures).toEqual([]);
    });
