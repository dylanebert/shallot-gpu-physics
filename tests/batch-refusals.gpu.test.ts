import { test as bunTest, expect } from "bun:test";
import { CONTACT_FLOATS, HULL_WORDS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import {
    CudaCartpoleBatch,
    CudaGo1Batch,
    CudaHumanoidBatch,
    CudaOp3Batch,
    CudaPositionBatch,
    CudaRagdollBatch,
    cudaAvailable,
} from "../src/cuda";
import { GO1_HOME, go1Joints, go1Rows } from "../src/go1-rows";
import { JOINT_FLOATS, type SceneRows } from "../src/scene";

const test = bunTest.skipIf(!cudaAvailable());

/** A Go1 scene with one row edited; its hulls, shapes and contacts are fresh arrays. */
function edited(edit: (scene: SceneRows, ids: Record<"joints" | "shapes", Uint32Array>) => void) {
    const scene = go1Rows();
    edit(scene, {
        joints: new Uint32Array(scene.joints.buffer),
        shapes: new Uint32Array(scene.shapes.buffer),
    });
    return scene;
}
const open = (edit: Parameters<typeof edited>[0], worlds = 1) =>
    new CudaRagdollBatch(worlds, edited(edit));
/** Bytes of the first hull's edges (origin, face, next), then its vertices' and faces' first edges. */
const hullBytes = (scene: SceneRows) => new Uint8Array(scene.hulls!.buffer);
const EDGES = 4 * 455,
    VERTEX_EDGES = 4 * 647,
    FACE_EDGES = 4 * 663;

const scenes: [string, string | RegExp, () => unknown][] = [
    ["no world", "World count must be a positive safe integer", () => open(() => {}, 0)],
    ["half a world", "World count must be a positive safe integer", () => open(() => {}, 0.5)],
    ["too many worlds", "World count exceeds CUDA device limits", () => open(() => {}, 65536)],
    [
        "more rows than the device holds",
        /^CUDA batch of 65535 worlds needs at least \d+ row bytes; \d+ device bytes free$/,
        () => new CudaOp3Batch(65535),
    ],
    ...(
        [
            ["no substep", { subStepCount: 0 }],
            ["a fraction of a step", { stepsPerFrame: 1.5 }],
            ["more steps than an index holds", { subStepCount: 65536, stepsPerFrame: 65536 }],
        ] as [string, Partial<SceneRows>][]
    ).map(([name, steps]): (typeof scenes)[number] => [
        name,
        "Invalid CUDA scene step counts",
        () => open((s) => Object.assign(s, steps)),
    ]),
    [
        "a NaN joint rate",
        "Invalid scene step parameters",
        () => open((s) => (s.jointHertz = Number.NaN)),
    ],
    [
        "a negative contact speed",
        "Invalid scene step parameters",
        () => open((s) => (s.contactSpeed = -1)),
    ],
    ["a lone body", "Invalid scene dimensions", () => open((s) => (s.bodyCount = 1))],
    ["33 bodies", "Invalid scene dimensions", () => open((s) => (s.bodyCount = 33))],
    [
        "an unknown joint type",
        "Unsupported CUDA joint type",
        () => open((_, { joints }) => (joints[2] = 4)),
    ],
    [
        "contacts without shapes",
        "Invalid shape, contact, broad-phase or joint order dimensions",
        () => open((s) => (s.shapes = new Float32Array())),
    ],
    [
        "contacts without a lifecycle",
        "Invalid shape, contact, broad-phase or joint order dimensions",
        () => open((s) => (s.dynamicContacts = false)),
    ],
    [
        "part of a hull",
        "Invalid CUDA hull row size",
        () => open((s) => (s.hulls = s.hulls!.slice(1))),
    ],
    ["65 hull vertices", "Invalid CUDA hull counts", () => open((s) => (s.hulls![4] = 65))],
    ["an odd edge count", "Invalid CUDA hull counts", () => open((s) => (s.hulls![6] -= 1))],
    [
        "an edge off the hull",
        "Invalid CUDA hull edge",
        () => open((s) => (hullBytes(s)[EDGES] = 200)),
    ],
    [
        "a face that starts on another's edge",
        "Invalid CUDA hull face loop",
        () =>
            open((s) => {
                const bytes = hullBytes(s);
                bytes[FACE_EDGES] = bytes[FACE_EDGES + 1];
            }),
    ],
    [
        "a vertex that starts on another's edge",
        "Invalid CUDA hull vertex loop",
        () =>
            open((s) => {
                const bytes = hullBytes(s);
                bytes[VERTEX_EDGES] = bytes[VERTEX_EDGES + 1];
            }),
    ],
    [
        "an unknown shape",
        "Unsupported CUDA shape type or hull index",
        () => open((_, { shapes }) => (shapes[SHAPE_FLOATS + 1] = 4)),
    ],
    [
        "a hull the scene lacks",
        "Unsupported CUDA shape type or hull index",
        () =>
            open((s, { shapes }) => {
                const hull = shapes.findIndex(
                    (x, i) => i % SHAPE_FLOATS === 1 && x === SHAPE_KIND.hull,
                );
                shapes[hull + 1] = s.hulls!.length / HULL_WORDS;
            }),
    ],
    [
        "a contact with a shape the scene lacks",
        "Invalid CUDA contact shape index",
        () => open((s) => (s.contacts[5] = s.shapes.length / SHAPE_FLOATS)),
    ],
    [
        "a round shape before the ground's box",
        "Unsupported CUDA contact pair order",
        () =>
            open((s, { shapes }) => {
                for (let o = 0; o < s.contacts.length; o += CONTACT_FLOATS) {
                    const b = s.contacts[o + 5];
                    if (s.contacts[o + 4] !== 0 || shapes[b * SHAPE_FLOATS + 1] >= SHAPE_KIND.box)
                        continue;
                    s.contacts.set([b, 0], o + 4);
                    return;
                }
            }),
    ],
    [
        "a contact that bounces",
        "Unsupported CUDA contact restitution",
        () => open((s) => (new Float32Array(s.contacts.buffer)[10] = 0.5)),
    ],
    [
        "a drive for fewer joints",
        "Invalid drive size",
        () =>
            new CudaPositionBatch(1, go1Rows(), go1Joints().slice(1), GO1_HOME, () => ({
                midpoint: 0,
                range: [-1, 1],
                maxForce: 1,
                kp: 1,
            })),
    ],
];

const refuses = (name: string, message: string | RegExp, call: () => unknown) =>
    expect(call, name).toThrow(typeof message === "string" ? new Error(message) : message);

test("a scene the step cannot hold is refused", () => {
    // The unedited scene opens, so each refusal is its edit's.
    open(() => {}).dispose();
    for (const [name, message, call] of scenes) refuses(name, message, call);
});

test("a call that does not fit its batch is refused and changes nothing", () => {
    const go1 = new CudaGo1Batch(2),
        cartpole = new CudaCartpoleBatch(2),
        humanoid = new CudaHumanoidBatch(2);
    const f = (n: number) => new Float32Array(n),
        u = (n: number) => new Uint32Array(n);
    const substep = (n: number) => ({ substep: n, stage: "solve" as const });
    const bodies = 2 * 14 * 68;
    try {
        go1.step();
        const before = go1.rows();
        const calls: [string, string, () => unknown][] = [
            ["targets", "Invalid target size", () => go1.setTargets(f(12))],
            ["forces", "Invalid input size", () => cartpole.setForces(f(1))],
            ["actions", "Invalid input size", () => humanoid.setActions(f(21))],
            ["a mask", "Invalid reset size", () => go1.reset(u(1), f(2 * 13 * 16))],
            ["states", "Invalid reset size", () => go1.reset(u(2), f(13 * 16))],
            ["planar states", "Invalid reset size", () => cartpole.reset(u(2), f(4))],
            ["a template mask", "Invalid reset size", () => humanoid.reset(u(3))],
            ["a row read past the last world", "Invalid readback size", () => go1.rows(2, 1)],
            ["a first world past the last", "Invalid readback range", () => go1.rows(1, 3)],
            [
                "a body write past the end",
                "Invalid row write size",
                () => go1.writeBodies(bodies, f(1)),
            ],
            [
                "a joint write past the end",
                "Invalid row write size",
                () => go1.writeJoints(24 * JOINT_FLOATS - 1, f(2)),
            ],
            ["a profile", "Invalid CUDA profile destination size", () => go1.profileStep(f(3))],
            [
                "a stop's color",
                "CUDA stage stops do not support a color",
                () => go1.step({ ...substep(0), color: 1 }),
            ],
            ["a stop past the frame", "Invalid CUDA stage stop", () => go1.step(substep(16))],
            ["a stop before it", "Invalid CUDA stage stop", () => go1.step(substep(-1))],
            ["a stop past the pass", "Invalid CUDA stage stop", () => go1.stepPhysics(substep(4))],
            [
                "a stop between substeps",
                "Invalid CUDA stage stop",
                () => go1.stepPhysics(substep(0.5)),
            ],
            [
                "an unknown stage",
                "Invalid CUDA stage stop",
                () => go1.step({ substep: 0, stage: "contacts" as "solve" }),
            ],
        ];
        for (const [name, message, call] of calls) refuses(name, message, call);
        expect(go1.rows()).toEqual(before);
    } finally {
        for (const batch of [go1, cartpole, humanoid]) batch.dispose();
    }
});
