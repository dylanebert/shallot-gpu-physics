// Localizes a humanoid difference within one stage (bun --preload ./tests/preload.ts tests/localize.ts
// <step> <substep> <stage>): at world 0, the port and upstream compared after each graph color of that
// stage, the constraints of the color where bodies part, and, for its contacts, the port's prepared
// constraint data against upstream's lanes before the stage, then upstream's color fed the port's
// bodies and those contacts' lanes, to separate prepared data from the stage's arithmetic.
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { CONTACT_LANES, type SolverStage, type StageBody } from "box3d-oracle/bin/step.ts";
import { ACTION_COUNT, HumanoidBatch } from "../src";
import { CONTACT_FLOATS } from "../src/contacts";
import { humanoidRows } from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";
import { BOX3D_SHA, humanoidScene, openStepOracle, portState } from "./step-oracle";

const [step, substep, stage] = [
    Number(process.argv[2]),
    Number(process.argv[3]),
    process.argv[4] as SolverStage,
];
const BEFORE: Record<SolverStage, { substep: number; stage: SolverStage } | undefined> = {
    velocities: substep > 0 ? { substep: substep - 1, stage: "relax" } : undefined,
    warm: { substep, stage: "velocities" },
    solve: { substep, stage: "warm" },
    positions: { substep, stage: "solve" },
    relax: { substep, stage: "positions" },
};
const WORLDS = 4;
const rows = humanoidRows();
const scene = humanoidScene();
const actions = (s: number, world: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((s - 1) / 20) + (world % 2 === 0 ? 0 : 3 + m)) % 2 === 0 ? 1 : -1,
    );
const app = await openGpuApp({ defaults: false, plugins: [{ name: "localize", gpu: {} }] });
const gpu = app.world.gpu.device;
const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });

async function runTo(last: number) {
    const batch = new HumanoidBatch(gpu, WORLDS);
    let previous = oracle.initial;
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
        const before = await batch.rows();
        const state = portState(rows, before, 0, 0, previous);
        if (s === last) return { batch, state };
        batch.step();
        previous = await oracle.step(state);
    }
}
/** The port's rows at world 0 after a stop within step `step`. */
async function portAt(stop: { substep: number; stage: SolverStage; color?: number }) {
    const { batch, state } = await runTo(step);
    const encoder = gpu.createCommandEncoder();
    batch.encode(encoder, undefined, stop);
    gpu.queue.submit([encoder.finish()]);
    const r = await batch.rows();
    batch.dispose();
    return {
        state,
        bodies: new Float32Array(r.bodies.buffer),
        contacts: new Float32Array(r.contacts.buffer),
        ids: r.contacts,
    };
}
const body = (f: Float32Array, i: number): StageBody => {
    const o = i * BODY_FLOATS;
    return {
        linearVelocity: [f[o + 8], f[o + 9], f[o + 10]],
        angularVelocity: [f[o + 12], f[o + 13], f[o + 14]],
        deltaPosition: [f[o + 16], f[o + 17], f[o + 18]],
        deltaRotation: [f[o + 20], f[o + 21], f[o + 22], f[o + 23]],
    };
};
const distance = (a: readonly number[], b: readonly number[]) =>
    Math.hypot(...b.map((x, i) => a[i] - x));

const { state } = await runTo(step);
const direct = await oracle.step(state);
const colors = [
    ...new Set([
        ...direct.joints.map((j) => j.color),
        ...direct.contacts.filter((c) => c.touching && c.color >= 0).map((c) => c.color),
    ]),
].sort((a, b) => a - b);
// After each color of the stage: every body's angular velocity, port against upstream.
const byColor: {
    color: number;
    all: number[];
    joints: { joint: number; kind: string; bodies: number[] }[];
    contacts: { id: number; bodies: number[] }[];
}[] = [];
for (const color of colors) {
    const port = await portAt({ substep, stage, color });
    const upper = (await oracle.step({ ...state, stop: { substep, stage, color } })).stage!;
    byColor.push({
        color,
        all: upper.bodies.map((b, i) =>
            b ? distance(body(port.bodies, i).angularVelocity, b.angularVelocity) : 0,
        ),
        joints: direct.joints.flatMap((j, i) =>
            j.color === color
                ? [
                      {
                          joint: i,
                          kind: scene.joints[i].kind,
                          bodies: [scene.joints[i].bodyA, scene.joints[i].bodyB],
                      },
                  ]
                : [],
        ),
        contacts: direct.contacts
            .filter((c) => c.touching && c.color === color)
            .map((c) => ({
                id: c.id,
                bodies: [scene.shapes[c.shapeA].body, scene.shapes[c.shapeB].body],
            })),
    });
}
// For bodies 12 and 13, the color across which each parts most; at each such color, the port's prepared
// data for its contacts before the color against upstream's lanes, and upstream's color fed the port.
const errorOf = (n: number, i: number) => (n < 0 ? 0 : byColor[n].all[i]);
const parting = [
    ...new Set(
        [12, 13].map((i) => {
            let best = 0;
            for (let n = 1; n < byColor.length; n++)
                if (errorOf(n, i) - errorOf(n - 1, i) > errorOf(best, i) - errorOf(best - 1, i))
                    best = n;
            return best;
        }),
    ),
];
// The port's prepared contact data, by the names of CONTACT_LANES, at its row offsets where it keeps them.
const PORT: Partial<Record<(typeof CONTACT_LANES)[number], number>> = {
    normalImpulse0: 60,
    normalImpulse1: 76,
    totalNormalImpulse0: 61,
    totalNormalImpulse1: 77,
    frictionImpulseX: 36,
    frictionImpulseY: 37,
    twistImpulse: 39,
    rollingImpulseX: 40,
    rollingImpulseY: 41,
    rollingImpulseZ: 42,
    baseSeparation0: 55,
    baseSeparation1: 71,
    normalX: 12,
    normalY: 13,
    normalZ: 14,
    tangent1X: 16,
    tangent1Y: 17,
    tangent1Z: 18,
    tangent2X: 20,
    tangent2Y: 21,
    tangent2Z: 22,
    centerAX: 24,
    centerAY: 25,
    centerAZ: 26,
    centerBX: 28,
    centerBY: 29,
    centerBZ: 30,
    twistMass: 38,
    anchorAX0: 52,
    anchorAY0: 53,
    anchorAZ0: 54,
    anchorBX0: 56,
    anchorBY0: 57,
    anchorBZ0: 58,
    normalMass0: 59,
    leverArm0: 63,
    anchorAX1: 68,
    anchorAY1: 69,
    anchorAZ1: 70,
    anchorBX1: 72,
    anchorBY1: 73,
    anchorBZ1: 74,
    normalMass1: 75,
    leverArm1: 79,
};
const localized = [];
for (const n of parting) {
    const { color } = byColor[n];
    const preStop = n > 0 ? { substep, stage, color: byColor[n - 1].color } : BEFORE[stage]!;
    const pre = await portAt(preStop);
    const watch = byColor[n].contacts.map((c) => ({
        id: c.id,
        lanes: new Array(CONTACT_LANES.length).fill(0),
    }));
    const upperPre = (
        await oracle.step({
            ...state,
            stop: preStop,
            inject: { substep: 99, stage, color, bodies: [], contacts: watch },
        })
    ).stage!;
    const rowOf = (id: number) => {
        for (let c = 0; c < rows.contacts.length / CONTACT_FLOATS; c++)
            if (pre.ids[c * CONTACT_FLOATS + 7] === id && pre.ids[c * CONTACT_FLOATS + 6] & 1)
                return c * CONTACT_FLOATS;
        throw new Error(`no live port row for contact ${id}`);
    };
    const contacts = byColor[n].contacts.map((c) => {
        const o = rowOf(c.id);
        const lanes = upperPre.contacts[c.id];
        const differ = CONTACT_LANES.flatMap((name, k) => {
            const at = PORT[name];
            if (at === undefined) return [];
            const port = pre.contacts[o + at];
            const upper = lanes[k];
            const d = Math.abs(port - upper) / Math.max(1, Math.abs(upper));
            return d > 1e-5 ? [{ lane: name, port, upper, relative: d }] : [];
        });
        return {
            id: c.id,
            bodies: c.bodies,
            differ,
            lanes: CONTACT_LANES.map((name, k) =>
                PORT[name] === undefined || !Number.isFinite(pre.contacts[o + PORT[name]!])
                    ? lanes[k]
                    : pre.contacts[o + PORT[name]!],
            ),
        };
    });
    const bodies = upperPre.bodies.flatMap((b, i) =>
        b ? [{ index: i, ...body(pre.bodies, i) }] : [],
    );
    const after = await portAt({ substep, stage, color });
    const stop = { substep, stage, color };
    const unfed = (await oracle.step({ ...state, stop })).stage!;
    const bodiesOnly = (
        await oracle.step({
            ...state,
            stop,
            inject: { substep, stage, color, bodies, contacts: [] },
        })
    ).stage!;
    const both = (
        await oracle.step({
            ...state,
            stop,
            inject: {
                substep,
                stage,
                color,
                bodies,
                contacts: contacts.map(({ id, lanes }) => ({ id, lanes })),
            },
        })
    ).stage!;
    // Which of the port's lanes carry it: each group of them alone fed with the port's bodies, the
    // rest upstream's own.
    const GROUPS: Record<string, RegExp> = {
        impulses: /^(normalImpulse|totalNormalImpulse|frictionImpulse|twistImpulse|rollingImpulse)/,
        separations: /^baseSeparation/,
        geometry: /^(normal[XYZ]|tangent[12]|center[AB]|anchor[AB]|leverArm)/,
        masses: /^(normalMass|twistMass)/,
    };
    const groups: Record<string, number[]> = {};
    for (const [group, pattern] of Object.entries(GROUPS)) {
        const lanes = contacts.map(({ id, lanes: portLanes }) => ({
            id,
            lanes: CONTACT_LANES.map((name, k) =>
                pattern.test(name) || !Number.isFinite(upperPre.contacts[id][k])
                    ? portLanes[k]
                    : upperPre.contacts[id][k],
            ),
        }));
        const fedGroup = (
            await oracle.step({
                ...state,
                stop,
                inject: { substep, stage, color, bodies, contacts: lanes },
            })
        ).stage!;
        groups[group] = [12, 13].map((i) =>
            distance(body(after.bodies, i).angularVelocity, fedGroup.bodies[i]!.angularVelocity),
        );
    }
    const absolute = contacts.map(({ id, lanes: portLanes }) => ({
        id,
        lanes: CONTACT_LANES.flatMap((name, k) =>
            PORT[name] === undefined || portLanes[k] === upperPre.contacts[id][k]
                ? []
                : [
                      {
                          lane: name,
                          port: portLanes[k],
                          upper: upperPre.contacts[id][k],
                          difference: portLanes[k] - upperPre.contacts[id][k],
                      },
                  ],
        )
            .sort((x, y) => Math.abs(y.difference) - Math.abs(x.difference))
            .slice(0, 8),
    }));
    localized.push({
        color,
        joints: byColor[n].joints,
        groups,
        absolute,
        shapes: byColor[n].contacts.map((c) => ({
            id: c.id,
            kinds: direct.contacts
                .filter((d) => d.id === c.id)
                .flatMap((d) => [scene.shapes[d.shapeA].kind, scene.shapes[d.shapeB].kind]),
        })),
        contacts: contacts.map(({ lanes: _, ...c }) => c),
        fed: [12, 13].map((i) => ({
            body: i,
            before: errorOf(n - 1, i),
            unfed: distance(
                body(after.bodies, i).angularVelocity,
                unfed.bodies[i]!.angularVelocity,
            ),
            bodiesOnly: distance(
                body(after.bodies, i).angularVelocity,
                bodiesOnly.bodies[i]!.angularVelocity,
            ),
            bodiesAndContacts: distance(
                body(after.bodies, i).angularVelocity,
                both.bodies[i]!.angularVelocity,
            ),
        })),
    });
}
console.log(
    JSON.stringify({
        step,
        substep,
        stage,
        byColor: byColor.map(({ all, ...e }) => ({ ...e, body12: all[12], body13: all[13] })),
        localized,
    }),
);
oracle.close();
app.dispose();
process.exit(0);
