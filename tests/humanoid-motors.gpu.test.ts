import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { ACTION_COUNT } from "../src";
import {
    axisAngle,
    humanoidModel,
    humanoidTorques,
    motors,
    parts,
    qmul,
    rotate,
    UP,
} from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";
import { HUMANOID_BACKENDS } from "./humanoid-backend";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 60_000));

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
const deg = Math.PI / 180;
const model = humanoidModel();

function random(seed: number) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 2 ** 32;
    };
}
/** MuJoCo's kinematics at hinge angles q (per part, MJCF order): body rotations in the port's
 * y-up world, and each hinge's world axis as the hinges before it in its body carry it. */
function mujocoPose(q: number[][]) {
    const rotations: Q4[] = [];
    const axes: V3[][] = [];
    parts.forEach((part, i) => {
        const parent = part.parent < 0 ? ([0, 0, 0, 1] as Q4) : rotations[part.parent];
        const [w, x, y, z] = part.quat ?? [1, 0, 0, 0];
        const l = Math.hypot(w, x, y, z);
        let r = qmul(parent, [x / l, y / l, z / l, w / l]);
        axes.push(
            part.hinges.map((h, k) => {
                const axis = rotate(
                    r,
                    h.axis.map((v) => v / Math.hypot(...h.axis)),
                );
                r = qmul(r, axisAngle(h.axis, q[i][k]));
                return axis;
            }),
        );
        rotations.push(r);
    });
    return {
        rotations: [[0, 0, 0, 1] as Q4, ...rotations.map((r) => qmul(UP, r))],
        axes: axes.map((a) => a.map((v) => rotate(UP, v))),
    };
}
const subtree = (part: number) =>
    parts.flatMap((_, i) => {
        for (let p = i; p >= 0; p = parts[p].parent) if (p === part) return [i + 1];
        return [];
    });
/** Generalized force on each hinge by virtual work: a hinge's rate turns every body below it
 * about its world axis, so its force is the axis dotted with those bodies' summed torque. */
function generalized(torques: readonly (readonly number[])[], axes: V3[][]) {
    return motors.map(([part, hinge]) => {
        const sum = [0, 1, 2].map((k) => subtree(part).reduce((s, b) => s + torques[b][k], 0));
        const w = axes[part][hinge];
        return sum[0] * w[0] + sum[1] * w[1] + sum[2] * w[2];
    });
}

for (const backend of HUMANOID_BACKENDS) {
    const run = backend.skip ? test.skip : test;
    run(
        `${backend.name}: each motor's torques equal MuJoCo's generalized force on its own hinge only, at off-axis poses`,
        async () => {
            const r = random(5);
            const poses = Array.from({ length: 32 }, () =>
                mujocoPose(
                    parts.map((p) =>
                        p.hinges.map((h) => (h.range[0] + r() * (h.range[1] - h.range[0])) * deg),
                    ),
                ),
            );
            // One motor at a time at full scale, then all at once with mixed controls.
            const cases = [
                ...motors.map((_, m) =>
                    Float32Array.from({ length: ACTION_COUNT }, (_, k) => (k === m ? 1 : 0)),
                ),
                Float32Array.from({ length: ACTION_COUNT }, () => 2 * r() - 1),
            ];
            const worlds = poses.length * cases.length;
            const batch = await backend.open(worlds);
            const bodies = model.bodies.length;
            try {
                const rows = await batch.values();
                const actions = new Float32Array(worlds * ACTION_COUNT);
                let worst = 0;
                for (const [p, pose] of poses.entries())
                    cases.forEach((action, c) => {
                        const w = p * cases.length + c;
                        for (let b = 0; b < bodies; b++)
                            rows.set(pose.rotations[b], (w * bodies + b) * BODY_FLOATS + 4);
                        actions.set(action, w * ACTION_COUNT);
                        const expected = motors.map(([, , gear], m) => gear * action[m]);
                        const q = generalized(
                            humanoidTorques(model, pose.rotations, action),
                            pose.axes,
                        );
                        q.forEach((v, m) => {
                            worst = Math.max(worst, Math.abs(v - expected[m]));
                            expect(Math.abs(v - expected[m])).toBeLessThan(1e-9);
                        });
                    });
                batch.writeBodies(rows);
                batch.setActions(actions);
                batch.applyActions();
                const out = await batch.values();
                let worstGpu = 0;
                for (const [p, pose] of poses.entries())
                    cases.forEach((action, c) => {
                        const w = p * cases.length + c;
                        const torques = Array.from({ length: bodies }, (_, b) =>
                            Array.from(
                                out.subarray(
                                    (w * bodies + b) * BODY_FLOATS + 56,
                                    (w * bodies + b) * BODY_FLOATS + 59,
                                ),
                            ),
                        );
                        generalized(torques, pose.axes).forEach((v, m) => {
                            const expected = motors[m][2] * action[m];
                            worstGpu = Math.max(worstGpu, Math.abs(v - expected));
                            expect(Math.abs(v - expected)).toBeLessThan(1e-3);
                        });
                    });
                console.log(
                    JSON.stringify({
                        adapter: batch.adapter,
                        poses: poses.length,
                        cases: cases.length,
                        worst,
                        worstGpu,
                    }),
                );
            } finally {
                batch.dispose();
            }
        },
    );
}
