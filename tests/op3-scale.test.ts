import { expect, test } from "bun:test";
import { CONTACT_FLOATS, SHAPE_FLOATS } from "../src/contacts";
import { MIN_PRINCIPAL_MOMENT } from "../src/humanoid-rows";
import data from "../src/op3-model.json";
import { OP3_CONTACT_EXCLUDES, op3Joints, op3Model, op3Rows, op3Scale } from "../src/op3-rows";

for (const scale of [1, 1.83]) {
    test(`OP3 ${scale}x admits exactly the full-geometry Box3D contact pairs`, () => {
        const model = op3Model(scale);
        const rows = op3Rows(scale);
        const owners = [0, ...model.flatMap((b, i) => b.geometries.map(() => i + 1))];
        const shapes = new Uint32Array(rows.shapes.buffer);
        expect(
            Array.from(
                { length: shapes.length / SHAPE_FLOATS },
                (_, i) => shapes[i * SHAPE_FLOATS],
            ),
        ).toEqual(owners);
        const exclude = new Set(OP3_CONTACT_EXCLUDES.map(([a, b]) => [a, b].sort().join("/")));
        const expected: string[] = [];
        for (let a = 0; a < owners.length; a++) {
            for (let b = a + 1; b < owners.length; b++) {
                const ia = owners[a],
                    ib = owners[b];
                if (ia === ib) continue;
                if (ia !== 0) {
                    const A = model[ia - 1],
                        B = model[ib - 1];
                    if (
                        A.parent === ib - 1 ||
                        B.parent === ia - 1 ||
                        exclude.has([A.name, B.name].sort().join("/"))
                    )
                        continue;
                }
                expected.push(`${a}/${b}`);
            }
        }
        const actual: string[] = [];
        for (let i = 0; i < rows.contacts.length; i += CONTACT_FLOATS) {
            const a = rows.contacts[i + 4],
                b = rows.contacts[i + 5];
            expect([rows.contacts[i], rows.contacts[i + 1]]).toEqual([owners[a], owners[b]]);
            actual.push(`${Math.min(a, b)}/${Math.max(a, b)}`);
        }
        expect(actual.sort()).toEqual(expected.sort());
    });
}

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
