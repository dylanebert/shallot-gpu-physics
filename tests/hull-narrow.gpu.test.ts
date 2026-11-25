import { expect, test } from "bun:test";
import { nextState } from "box3d-oracle/bin/step.ts";
import { CONTACT_FLOATS, HULL_WORDS, SHAPE_FLOATS } from "../src/contacts";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { go1Rows } from "../src/go1-rows";
import { BODY_FLOATS, type SceneRows } from "../src/scene";
import { BOX3D_SHA, go1Scene, openStepOracle, portResult } from "./step-oracle";

// Go1 hold step 295, contact 152: right-rear hip hull versus foot sphere.
const poses = [
    {
        origin: [0.8169273138046265, 0.1264677196741104, -0.21458736062049866],
        rotation: [
            0.6936504244804382, -0.055599432438611984, -0.2235923558473587, -0.6824692487716675,
        ],
    },
    {
        origin: [1.0039454698562622, 0.010404393076896667, -0.17127856612205505],
        rotation: [
            -0.37223297357559204, 0.6382462382316589, -0.6725326776504517, 0.04223942756652832,
        ],
    },
] satisfies { origin: [number, number, number]; rotation: [number, number, number, number] }[];

type Pose = (typeof poses)[number];
async function narrowPair(ids: [number, number], pairPoses: [Pose, Pose]) {
    const original = go1Rows();
    const shapes = new Float32Array(2 * SHAPE_FLOATS);
    const shapeWords = new Uint32Array(shapes.buffer);
    for (const [i, id] of ids.entries()) {
        shapes.set(
            original.shapes.subarray(id * SHAPE_FLOATS, (id + 1) * SHAPE_FLOATS),
            i * SHAPE_FLOATS,
        );
        shapeWords[i * SHAPE_FLOATS] = i;
    }
    const hullIndex = ids.indexOf(26) * SHAPE_FLOATS + 2;
    const hull = shapeWords[hullIndex];
    shapeWords[hullIndex] = 0;
    const bodies = new Float32Array(2 * BODY_FLOATS);
    for (const [i, pose] of pairPoses.entries()) {
        bodies.set(pose.origin, i * BODY_FLOATS);
        bodies.set(pose.rotation, i * BODY_FLOATS + 4);
        bodies.set(pose.origin, i * BODY_FLOATS + 60);
        bodies[i * BODY_FLOATS + 23] = 1;
        bodies[i * BODY_FLOATS + 24] = ids[i] === 0 ? 0 : 1;
    }
    const contacts = new Uint32Array(CONTACT_FLOATS);
    contacts.set([0, 1, 0xffffffff, 0, 0, 1]);
    const rows: SceneRows = {
        gravity: [0, 0, 0],
        bodyCount: 2,
        jointCount: 0,
        colors: [0],
        bodies,
        joints: new Float32Array(),
        contacts,
        shapes,
        hulls: original.hulls!.slice(hull * HULL_WORDS, (hull + 1) * HULL_WORDS),
        contactColors: [0],
        dynamicContacts: true,
    };
    const scene = go1Scene();
    const oracle = await openStepOracle(
        BOX3D_SHA,
        {
            world: { ...scene.world, gravity: [0, 0, 0] },
            bodies: pairPoses.map(({ origin, rotation }, i) => ({
                type: ids[i] === 0 ? "static" : "dynamic",
                position: origin,
                rotation,
            })),
            shapes: ids.map((id, body) => ({ ...scene.shapes[id], body })),
            joints: [],
        },
        undefined,
        { lanes: 0 },
    );
    const batch = new CudaRagdollBatch(1, rows);
    try {
        const input = nextState(oracle.initial);
        for (const [i, b] of input.bodies.entries())
            Object.assign(b, pairPoses[i], { center: pairPoses[i].origin });
        const native = (await oracle.step(input)).contacts[0];
        batch.step({ substep: 0, stage: "velocities" });
        const output = batch.rows();
        return {
            native,
            words: output.contacts,
            port: portResult(rows, output, 0).result.contacts[0],
        };
    } finally {
        batch.dispose();
        await oracle.close();
    }
}

test.skipIf(!cudaAvailable())(
    "Go1 hull–sphere keeps Box3D's one-vertex witness at the progress boundary",
    async () => {
        const { native, words, port } = await narrowPair([26, 33], [poses[0], poses[1]]);
        expect(native.cache[1] & 0xffff).toBe(1);
        expect(words[11] & 7).toBe(1);
        expect((words[11] >>> 3) & 63).toBe((native.cache[1] >>> 16) & 255);
        expect(port.manifold?.points.map((p) => p.featureId)).toEqual([0]);
        const bits = (x: number) => new Uint32Array(Float32Array.of(x).buffer)[0];
        for (const [i, x] of port.manifold!.normal.entries())
            expect(Math.abs(bits(x) - bits(native.manifold!.normal[i]))).toBeLessThanOrEqual(3);
    },
    30_000,
);

test.skipIf(!cudaAvailable())(
    "Go1 floor–hull matches Box3D's incident vertex separation",
    async () => {
        // Go1 hold step 254, contact 158: floor against the right-rear hip hull.
        const { native, port } = await narrowPair(
            [0, 26],
            [
                { origin: [0, -1, 0], rotation: [0, 0, 0, 1] },
                {
                    origin: [-0.5819885730743408, 0.08779740333557129, -0.15775708854198456],
                    rotation: [
                        -0.2668971121311188, 0.7932376265525818, -0.40040653944015503,
                        -0.3731147348880768,
                    ],
                },
            ],
        );
        const feature = 19923244;
        const separation = native.manifold!.points.find((p) => p.featureId === feature)!.separation;
        expect(separation).toBe(0.01617741584777832);
        expect(port.manifold!.points.find((p) => p.featureId === feature)!.separation).toBe(
            separation,
        );
    },
    30_000,
);
