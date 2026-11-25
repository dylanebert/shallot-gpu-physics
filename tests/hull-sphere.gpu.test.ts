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

test.skipIf(!cudaAvailable())(
    "Go1 hull–sphere keeps Box3D's one-vertex witness at the progress boundary",
    async () => {
        const original = go1Rows();
        const shapes = new Float32Array(2 * SHAPE_FLOATS);
        const shapeWords = new Uint32Array(shapes.buffer);
        for (const [i, id] of [26, 33].entries()) {
            shapes.set(
                original.shapes.subarray(id * SHAPE_FLOATS, (id + 1) * SHAPE_FLOATS),
                i * SHAPE_FLOATS,
            );
            shapeWords[i * SHAPE_FLOATS] = i;
        }
        const hull = shapeWords[2];
        shapeWords[2] = 0;
        const bodies = new Float32Array(2 * BODY_FLOATS);
        for (const [i, pose] of poses.entries()) {
            bodies.set(pose.origin, i * BODY_FLOATS);
            bodies.set(pose.rotation, i * BODY_FLOATS + 4);
            bodies.set(pose.origin, i * BODY_FLOATS + 60);
            bodies[i * BODY_FLOATS + 23] = bodies[i * BODY_FLOATS + 24] = 1;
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
                bodies: poses.map(({ origin, rotation }) => ({
                    type: "dynamic",
                    position: origin,
                    rotation,
                })),
                shapes: [26, 33].map((id, body) => ({ ...scene.shapes[id], body })),
                joints: [],
            },
            undefined,
            { lanes: 0 },
        );
        const batch = new CudaRagdollBatch(1, rows);
        try {
            const input = nextState(oracle.initial);
            for (const [i, b] of input.bodies.entries())
                Object.assign(b, poses[i], { center: poses[i].origin });
            const native = (await oracle.step(input)).contacts[0];
            expect(native.cache[1] & 0xffff).toBe(1);
            batch.step({ substep: 0, stage: "velocities" });
            const output = batch.rows();
            expect(output.contacts[11] & 7).toBe(1);
            expect((output.contacts[11] >>> 3) & 63).toBe((native.cache[1] >>> 16) & 255);
            const port = portResult(rows, output, 0).result.contacts[0];
            expect(port.manifold?.points.map((p) => p.featureId)).toEqual([0]);
            const normal = native.manifold!.normal;
            const actual = port.manifold!.normal;
            const bits = (x: number) => new Uint32Array(Float32Array.of(x).buffer)[0];
            for (const [i, x] of actual.entries())
                expect(Math.abs(bits(x) - bits(normal[i]))).toBeLessThanOrEqual(3);
        } finally {
            batch.dispose();
            await oracle.close();
        }
    },
    30_000,
);
