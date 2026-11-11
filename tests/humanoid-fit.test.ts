import { expect, test } from "bun:test";
import {
    axisAngle,
    basis,
    conjugate,
    humanoidModel,
    parts,
    qmul,
    rotate,
    swingAngle,
    twistAngle,
} from "../src/humanoid";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
const deg = Math.PI / 180;
const unit = (a: readonly number[]): V3 => {
    const l = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / l, a[1] / l, a[2] / l];
};
const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: readonly number[], b: readonly number[]): V3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
function random(seed: number) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 2 ** 32;
    };
}
/** Haar-uniform rotations (Shoemake). */
function rotations(n: number, seed: number): Q4[] {
    const r = random(seed);
    return Array.from({ length: n }, () => {
        const [u1, u2, u3] = [r(), r(), r()];
        const a = Math.sqrt(1 - u1),
            b = Math.sqrt(u1);
        return [
            a * Math.sin(2 * Math.PI * u2),
            a * Math.cos(2 * Math.PI * u2),
            b * Math.sin(2 * Math.PI * u3),
            b * Math.cos(2 * Math.PI * u3),
        ];
    });
}
function directions(n: number, seed: number): V3[] {
    const r = random(seed);
    return Array.from({ length: n }, () => {
        const z = 2 * r() - 1,
            p = 2 * Math.PI * r(),
            s = Math.sqrt(1 - z * z);
        return [s * Math.cos(p), s * Math.sin(p), z];
    });
}
const iou = (a: boolean[], b: boolean[]) => {
    let both = 0,
        either = 0;
    a.forEach((x, i) => {
        both += Number(x && b[i]);
        either += Number(x || b[i]);
    });
    return both / either;
};
const inRange = (q: number, range: readonly [number, number]) =>
    q >= range[0] * deg && q <= range[1] * deg;

const model = humanoidModel();
/** The child-frame rotation frame A puts the cone's center at: frameA = P C frameB. */
function centerOf(part: (typeof parts)[number], joint: (typeof model.joints)[number]): Q4 {
    const q = part.quat ?? [1, 0, 0, 0];
    const l = Math.hypot(...q);
    const parent: Q4 = [q[1] / l, q[2] / l, q[3] / l, q[0] / l];
    return qmul(conjugate(parent), qmul(joint.frameA, conjugate(joint.frameB)));
}
const groups = parts
    .map((part, i) => ({ part, joint: model.joints.find((j) => j.b === i + 1)! }))
    .filter(({ part }) => part.hinges.length > 1);

test("each three-hinge group's twist axis and cone maximize overlap with MuJoCo's ranges over rotations", () => {
    const samples = rotations(400_000, 7);
    for (const { part, joint } of groups.filter((g) => g.part.hinges.length === 3)) {
        const axes = part.hinges.map((h) => unit(h.axis));
        // MuJoCo: R = R1(q1) R2(q2) R3(q3), decomposed in the hinges' own basis.
        const handed = Math.sign(dot(cross(axes[0], axes[1]), axes[2]));
        const angles = (R: Q4) => {
            const column = (k: number) => {
                const v = rotate(R, axes[k]);
                return axes.map((a) => dot(a, v));
            };
            const [m0, m1, m2] = [column(0), column(1), column(2)];
            return [
                Math.atan2(-m2[1] * handed, m2[2]),
                Math.asin(Math.max(-1, Math.min(1, m2[0] * handed))),
                Math.atan2(-m1[0], m0[0]) * handed,
            ];
        };
        const r = random(3);
        for (let k = 0; k < 100; k++) {
            const q = part.hinges.map((h) => (h.range[0] + r() * (h.range[1] - h.range[0])) * deg);
            const R = axes.reduce((p, a, i) => qmul(p, axisAngle(a, q[i])), [0, 0, 0, 1] as Q4);
            for (const [i, x] of angles(R).entries()) expect(Math.abs(x - q[i])).toBeLessThan(1e-9);
        }
        const mujoco = samples.map((R) =>
            angles(R).every((q, k) => inRange(q, part.hinges[k].range)),
        );
        const centers = part.hinges.map((h) => ((h.range[0] + h.range[1]) / 2) * deg);
        const center = centerOf(part, joint);
        const box3d = (frameB: Q4, cone: number, lower: number, upper: number) =>
            samples.map((R) => {
                const rel = qmul(conjugate(frameB), qmul(qmul(conjugate(center), R), frameB));
                const t = twistAngle(rel);
                return swingAngle(rel) <= cone && t >= lower && t <= upper;
            });
        const chosen = iou(mujoco, box3d(joint.frameB, joint.cone, joint.lower, joint.upper));
        // The chosen cone is within sampling noise of the best four degrees either side.
        for (const offset of [-4, -2, 2, 4])
            expect(chosen).toBeGreaterThanOrEqual(
                iou(
                    mujoco,
                    box3d(joint.frameB, joint.cone + offset * deg, joint.lower, joint.upper),
                ) - 0.005,
            );
        // Either other hinge as the twist axis fits worse, at its own best cone.
        for (const t of [0, 1]) {
            const [x, y0] = [0, 1, 2].filter((k) => k !== t).map((k) => axes[k]);
            const y = dot(cross(x, y0), axes[t]) < 0 ? (y0.map((v) => -v) as V3) : y0;
            const frame = basis(x, y, axes[t]);
            const range = part.hinges[t].range.map((r) => r * deg - centers[t]);
            let best = 0;
            for (let cone = 20; cone <= 90; cone += 5)
                best = Math.max(best, iou(mujoco, box3d(frame, cone * deg, range[0], range[1])));
            expect(chosen).toBeGreaterThan(best);
        }
        console.log(JSON.stringify({ part: part.name, cone: part.cone, overlap: chosen }));
    }
}, 60_000);

test("each two-hinge group's cone maximizes overlap with MuJoCo's directions of the locked axis", () => {
    const samples = directions(400_000, 11);
    for (const { part, joint } of groups.filter((g) => g.part.hinges.length === 2)) {
        const [a1, a2] = part.hinges.map((h) => unit(h.axis));
        const t = unit(cross(a1, a2));
        // MuJoCo: t is carried to R1(q1) R2(q2) t, which inverts to the two hinge angles.
        const s2 = Math.sign(dot(rotate(axisAngle(a2, 0.3), t), a1));
        const s1 = Math.sign(dot(rotate(axisAngle(a1, 0.3), t), a2));
        const mujoco = samples.map((v) => {
            const q2 = s2 * Math.asin(Math.max(-1, Math.min(1, dot(v, a1))));
            const q1 = Math.atan2(s1 * dot(v, a2), dot(v, t));
            return inRange(q1, part.hinges[0].range) && inRange(q2, part.hinges[1].range);
        });
        // Box3D's cone is about frame A's z: the locked axis as the center pose carries it.
        const coneAxis = rotate(centerOf(part, joint), t);
        const box3d = (cone: number) =>
            samples.map((v) => Math.acos(Math.max(-1, Math.min(1, dot(v, coneAxis)))) <= cone);
        const chosen = iou(mujoco, box3d(joint.cone));
        for (const offset of [-4, -2, 2, 4])
            expect(chosen).toBeGreaterThanOrEqual(
                iou(mujoco, box3d(joint.cone + offset * deg)) - 0.005,
            );
        console.log(JSON.stringify({ part: part.name, cone: part.cone, overlap: chosen }));
    }
}, 60_000);
