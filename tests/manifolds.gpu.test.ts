// Every pair of shape kinds at random poses, one pair a world, cold and then warm, against native
// Box3D from the same state: each manifold, and the cache the next step reads.
import { test as bunTest, expect } from "bun:test";
import type { StepScene, StepShapeDef } from "box3d-oracle/bin/step.ts";
import { NO_ID } from "../src/broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { go1Rows } from "../src/go1-rows";
import { BODY_FLOATS, type SceneRows } from "../src/scene";
import { random } from "./batches";
import { openStageOracle } from "./stage-oracle";
import { convexCache, go1Scene, portResult, portState } from "./step-oracle";

const test = bunTest.skipIf(!cudaAvailable());
const WORLDS = 512;
type V3 = [number, number, number];

const go1 = go1Rows();
const go1Shapes = go1Scene().shapes;
/** The Go1 shape with the most vertices, and the next: cooked hulls as the port and Box3D hold them. */
const hulls = go1Shapes
    .map((shape, i) => ({ i, points: shape.kind === "hull" ? shape.points.length : 0 }))
    .sort((a, b) => b.points - a.points)
    .map(({ i }) => i);

type Kind = keyof typeof SHAPE_KIND;
/** A shape's row and its Box3D definition. Sizes are near 0.1 m, as a Go1 hull's. */
function shape(kind: Kind, body: number): { row: Float32Array; def: StepShapeDef } {
    const row = new Float32Array(SHAPE_FLOATS);
    const ids = new Uint32Array(row.buffer);
    const grown = 0.7 + 0.3 * body;
    let def: StepShapeDef;
    if (kind === "hull") {
        const i = hulls[body - 1];
        row.set(go1.shapes.subarray(i * SHAPE_FLOATS, (i + 1) * SHAPE_FLOATS));
        def = { ...go1Shapes[i], body };
    } else if (kind === "box") {
        const halfExtents: V3 = [0.12 * grown, 0.06 * grown, 0.09 * grown];
        row.set([...halfExtents, 0.01], 8);
        def = { body, kind, halfExtents };
    } else if (kind === "capsule") {
        const [center1, center2]: V3[] = [
            [-0.08 * grown, 0.01, 0],
            [0.07 * grown, 0, 0.02],
        ];
        row.set([...center1, 0.04, ...center2, 0.01], 4);
        def = { body, kind, center1, center2, radius: 0.04 };
    } else {
        const center: V3 = [0.01, 0.02, 0];
        row.set([...center, 0.06 * grown, ...center, 0.01], 4);
        def = { body, kind, center, radius: 0.06 * grown };
    }
    ids.set([body, SHAPE_KIND[kind]]);
    return { row, def: { ...def, friction: 0.5, categoryBits: 1n, maskBits: 1n } };
}

function scene(a: Kind, b: Kind): { rows: SceneRows; native: StepScene } {
    const shapes = [shape(a, 1), shape(b, 2)];
    // A reset places every body but the first, so an empty one stands there.
    const bodies = new Float32Array(3 * BODY_FLOATS);
    bodies[7] = bodies[23] = 1;
    for (const i of [1, 2])
        for (const lane of [7, 23, 24, 40, 45, 50]) bodies[i * BODY_FLOATS + lane] = 1;
    const contacts = new Uint32Array(CONTACT_FLOATS);
    contacts.set([1, 2, NO_ID, 0, 0, 1]);
    new Float32Array(contacts.buffer)[8] = 0.5;
    return {
        rows: {
            gravity: [0, 0, 0],
            bodyCount: 3,
            jointCount: 0,
            colors: [0],
            bodies,
            joints: new Float32Array(),
            contacts,
            shapes: Float32Array.from(shapes.flatMap(({ row }) => [...row])),
            hulls: go1.hulls,
            contactColors: [],
            dynamicContacts: true,
        },
        native: {
            world: { gravity: [0, 0, 0], timeStep: 1 / 60, subStepCount: 4 },
            bodies: [
                { type: "static", position: [0, 0, 0], rotation: [0, 0, 0, 1] },
                ...[1, 2].map((): StepScene["bodies"][number] => ({
                    type: "dynamic",
                    position: [0, 0, 0],
                    rotation: [0, 0, 0, 1],
                    massData: { mass: 1, center: [0, 0, 0], inertia: [1, 0, 0, 1, 0, 1] },
                })),
            ],
            shapes: shapes.map(({ def }) => def),
            joints: [],
        },
    };
}

/** A cache as Box3D reads it: a separating axis between two hulls, else a simplex. */
function cached(words: readonly number[], axis: boolean) {
    const value = new Float32Array(Uint32Array.of(words[0]).buffer)[0];
    if (axis)
        return {
            value,
            features: [words[1] & 255, (words[1] >>> 8) & 255, (words[1] >>> 16) & 255],
        };
    const bytes = new Uint8Array(Uint32Array.from(words).buffer);
    const count = bytes[4];
    return {
        value,
        features: [count, ...bytes.subarray(6, 6 + count), ...bytes.subarray(10, 10 + count)],
    };
}

const near = (a: ArrayLike<number>, b: readonly number[]) =>
    b.every((x, k) => Math.abs(a[k] - x) <= 2e-5);

const KINDS: [Kind, Kind][] = [
    ["sphere", "sphere"],
    ["capsule", "sphere"],
    ["capsule", "capsule"],
    ["box", "sphere"],
    ["box", "capsule"],
    ["box", "box"],
    ["box", "hull"],
    ["hull", "sphere"],
    ["hull", "capsule"],
    ["hull", "hull"],
];

for (const [a, b] of KINDS)
    test(`${a} and ${b}: cold and warm manifolds are Box3D's`, async () => {
        const { rows, native } = scene(a, b);
        const batch = new CudaRagdollBatch(WORLDS, rows);
        const oracle = await openStageOracle(native);
        const draw = random(29);
        const turn = () => {
            const q = [draw(), draw(), draw(), draw()];
            return q.map((x) => x / Math.hypot(...q));
        };
        try {
            const states = Float32Array.from(
                Array.from({ length: WORLDS }, () => [
                    ...[...[0, 0, 0, 0], ...turn(), ...new Array(8).fill(0)],
                    // From deep inside to just apart.
                    ...[0.17 * draw(), 0.17 * draw(), 0.17 * draw(), 0],
                    ...[...turn(), ...new Array(8).fill(0)],
                ]).flat(),
            );
            batch.reset(new Uint32Array(WORLDS).fill(1), states);
            const seen = { apart: 0, shallow: 0, deep: 0, most: 0 };
            const placed = batch.rows();
            let strays = 0;
            for (const pass of ["cold", "warm"]) {
                if (pass === "warm") {
                    // Back where they were but 2 mm on, within the slop a cached axis is kept over.
                    const bodies = new Float32Array(placed.bodies.slice().buffer);
                    for (let w = 0; w < WORLDS; w++)
                        for (const lane of [0, 60])
                            bodies[(3 * w + 2) * BODY_FLOATS + lane] += 0.002;
                    batch.writeBodies(0, bodies);
                }
                const before = batch.rows();
                batch.step();
                const after = batch.rows();
                const steps = Array.from({ length: WORLDS }, (_, w) =>
                    oracle.step(portState(rows, before, w, 0, oracle.initial)),
                );
                for (const [w, step] of steps.entries()) {
                    const at = `${pass} world ${w}`;
                    const [expected] = (await step).contacts;
                    const [contact] = portResult(rows, after, w).result.contacts;
                    expect(contact?.touching, at).toBe(expected?.touching);
                    if (!expected) continue;
                    const { points = [], normal = [] } = expected.manifold ?? {};
                    const port = contact.manifold!;
                    expect(
                        port.points.map((p) => p.featureId),
                        at,
                    ).toEqual(points.map((p) => p.featureId));
                    expect(near(port.normal, normal), `${at} normal ${port.normal} ${normal}`).toBe(
                        true,
                    );
                    for (const [i, p] of points.entries()) {
                        const q = port.points[i];
                        const close =
                            near(q.anchorA, p.anchorA) &&
                            near(q.anchorB, p.anchorB) &&
                            near([q.separation], [p.separation]);
                        expect(close, `${at} point ${i}`).toBe(true);
                    }
                    const words = convexCache(
                        rows,
                        after.contacts,
                        new Float32Array(after.contacts.buffer),
                        w * CONTACT_FLOATS,
                    );
                    if (words) {
                        const axis = SHAPE_KIND[b] >= SHAPE_KIND.box;
                        const [got, want] = [cached(words, axis), cached(expected.cache, axis)];
                        if (`${got.features}` !== `${want.features}`) {
                            strays++;
                            continue;
                        }
                        expect(
                            near([got.value], [want.value]),
                            `${at} cache ${got.value} ${want.value}`,
                        ).toBe(true);
                    }
                    const depth = Math.min(Infinity, ...points.map((p) => p.separation));
                    seen[depth === Infinity ? "apart" : depth < -0.02 ? "deep" : "shallow"]++;
                    seen.most = Math.max(seen.most, points.length);
                }
            }
            console.log(a, b, seen, { strays });
            // A box against a round shape keeps the port's fused relative frame, so a near tie can
            // settle on another simplex of the same witness: 33 of 1,024 for a capsule.
            const fused = a === "box" && SHAPE_KIND[b] < SHAPE_KIND.box;
            expect(strays).toBeLessThanOrEqual(fused ? 40 : 0);
            for (const n of Object.values(seen)) expect(n).toBeGreaterThan(0);
        } finally {
            oracle.close();
            batch.dispose();
        }
    });
