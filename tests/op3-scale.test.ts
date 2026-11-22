import { expect, test } from "bun:test";
import { MIN_PRINCIPAL_MOMENT } from "../src/humanoid-rows";
import data from "../src/op3-model.json";
import { op3Joints, op3Model, op3Rows, op3Scale } from "../src/op3-rows";

const s = 1.83;

const factors = op3Scale(s);
const expected = {
    length: s,
    mass: s ** 3,
    inertia: s ** 5,
    torque: s ** 4,
    damping: s ** 4.5,
    linearVelocity: Math.sqrt(s),
    angularVelocity: 1 / Math.sqrt(s),
    time: Math.sqrt(s),
    gravity: 1,
    contactSpeed: 3 * s ** 0.5,
};
for (const key of Object.keys(expected) as (keyof typeof expected)[]) {
    test(`OP3 race-scale factor: ${key}`, () =>
        expect(factors[key]).toBeCloseTo(expected[key], 12));
}

test("OP3 rows carry the scaled contact speed", () => {
    expect(op3Rows(s).contactSpeed).toBeCloseTo(3 * s ** 0.5, 12);
});

for (const scale of [1, s]) {
    test(`OP3 ${scale}x inertia includes the scaled rotor along its hinge`, () => {
        const model = op3Model(scale);
        for (const [i, b] of model.entries()) {
            const trace = b.inertia.reduce((sum, row, j) => sum + row[j], 0);
            const principalSum = data[i].moments.reduce(
                (sum, moment) => sum + Math.max(moment, MIN_PRINCIPAL_MOMENT),
                0,
            );
            expect(trace - principalSum * scale ** 5).toBeCloseTo(
                i === 0 ? 0 : 0.045 * scale ** 5,
                12,
            );
        }
    });
}

test("OP3 translates race scale into body, shape and drive data", () => {
    const base = op3Model();
    const scaled = op3Model(s);
    for (const [i, a] of base.entries()) {
        const b = scaled[i];
        expect(b.mass).toBeCloseTo(a.mass * s ** 3, 12);
        expect(b.rotation).toEqual(a.rotation);
        for (const k of [0, 1, 2]) {
            expect(b.center[k]).toBeCloseTo(a.center[k] * s, 12);
            expect(b.position[k]).toBeCloseTo(a.position[k] * s, 12);
            expect(b.offset[k]).toBeCloseTo(a.offset[k] * s, 12);
            for (const l of [0, 1, 2])
                expect(b.inertia[k][l]).toBeCloseTo(a.inertia[k][l] * s ** 5, 12);
            for (const [j, foot] of a.feet.entries()) {
                expect(b.feet[j].center[k]).toBeCloseTo(foot.center[k] * s, 12);
                expect(b.feet[j].halfExtents[k]).toBeCloseTo(foot.halfExtents[k] * s, 12);
            }
        }
    }
    const unscaled = op3Joints();
    for (const [i, j] of op3Joints(s).entries()) {
        // dampingRatio = damping * inverse rotary inertia / (4 pi hertz).
        // The three factors cancel at the race scale.
        expect(j.dampingRatio / unscaled[i].dampingRatio).toBeCloseTo(1, 12);
        expect(j.kp).toBeCloseTo(21.1 * s ** 4, 12);
        expect(j.maxForce).toBeCloseTo(5 * s ** 4, 12);
        expect(j.frictionLoss).toBeCloseTo(0.03 * s ** 4, 12);
        expect(j.hertz).toBeCloseTo(0.01 / Math.sqrt(s), 12);
    }
    expect(op3Rows(s).gravity).toEqual([0, -9.81, 0]);
});
