import { expect, test } from "bun:test";
import { ANT_GROUND_HALF_EXTENT, antModel, antRows } from "../src/ant-rows";
import { conjugate, invert, qmul, rotate, twistAngle } from "../src/humanoid-rows";
import { JOINT_FLOATS } from "../src/scene";

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const scaled = (actual: number, original: number, factor: number): void => {
    expect(actual).toBeCloseTo(original * factor, 12);
};

for (const s of [1, 0.585])
    test(`Ant at ${s}: MJCF masses, inertia, limits, drive and scale`, () => {
        const reference = antModel();
        const model = antModel(s);
        const rows = antRows(s);
        // Independent MuJoCo 3.17 compiled body_mass/body_inertia at the XML density.
        const sphere = 0.32724923474893675;
        const upper = [0.03915775372846671, 0.00011844189805957145, 0.0005679660831928001];
        const lower = [0.06759220453268026, 0.00020943214063305483, 0.0026747906600381815];
        scaled(model.bodies[0].mass, sphere + 4 * upper[0], s ** 3);
        const [auxMass, axial, transverse] = upper;
        const torsoInertia = [
            2 * (axial + transverse) + 0.04 * auxMass,
            2 * (axial + transverse) + 0.04 * auxMass,
            4 * transverse + 0.08 * auxMass,
        ];
        for (const [i, moment] of torsoInertia.entries())
            scaled(model.bodies[0].inertia[i][i], sphere * 0.025 + moment, s ** 5);
        expect(model.motors.map((m) => m.b)).toEqual([8, 9, 2, 3, 4, 5, 6, 7]);
        expect(rows.gravity).toEqual([0, -9.81, 0]);
        const extent = ANT_GROUND_HALF_EXTENT * s;
        expect(Array.from(rows.shapes.subarray(8, 11))).toEqual(
            [extent, s, extent].map(Math.fround),
        );
        expect(antRows(s, 1024).shapes[8]).toBe(1024);
        scaled(model.radius, 0.08, s);
        scaled(model.units.gear, 150, s ** 4);
        scaled(model.units.linearVelocity, 1, s ** 0.5);
        scaled(model.units.angularVelocity, 1, s ** -0.5);
        scaled(model.units.time, 1, s ** 0.5);
        for (const [i, b] of model.bodies.entries()) {
            const r = reference.bodies[i];
            expect(b.rotation).toEqual(r.rotation);
            for (const key of ["position", "center", "foot"] as const)
                for (const [j, x] of (b[key] ?? []).entries()) scaled(x, r[key]![j], s);
            for (const [j, row] of b.inertia.entries())
                for (const [k, x] of row.entries()) scaled(x, r.inertia[j][k], s ** 5);
        }
        for (const [i, j] of model.joints.entries()) {
            const ankle = i % 2;
            const b = model.bodies[j.b - 1];
            const [mass, along, across] = ankle ? lower : upper;
            scaled(b.mass, mass, s ** 3);
            scaled(
                b.inertia.reduce((sum, row, k) => sum + row[k], 0),
                along + 2 * across + 1,
                s ** 5,
            );
            const axis = rotate(j.frameB, [0, 0, 1]);
            const expectedAxis: [number, number, number] = ankle
                ? [i % 4 === 1 ? -Math.SQRT1_2 : Math.SQRT1_2, Math.SQRT1_2, 0]
                : [0, 0, 1];
            expect(j.axis).toEqual(expectedAxis);
            expect(Math.hypot(...axis.map((x, k) => x - expectedAxis[k]))).toBeLessThan(1e-12);
            scaled(
                dot(
                    axis,
                    b.inertia.map((row) => dot(row, axis)),
                ),
                across + 1,
                s ** 5,
            );
            const offset = i * JOINT_FLOATS;
            const midpoint = twistAngle(qmul(conjugate(j.frameB), j.frameA));
            const [lo, hi] = !ankle ? [-30, 30] : i === 1 || i === 7 ? [30, 70] : [-70, -30];
            expect(((rows.joints[offset + 60] + midpoint) * 180) / Math.PI).toBeCloseTo(lo, 5);
            expect(((rows.joints[offset + 61] + midpoint) * 180) / Math.PI).toBeCloseTo(hi, 5);
            for (const [k, x] of j.anchorA.entries()) scaled(x, reference.joints[i].anchorA[k], s);
            const mobility = [j.a, j.b].reduce(
                (sum, body) =>
                    sum +
                    dot(
                        axis,
                        invert(model.bodies[body - 1].inertia).map((row) => dot(row, axis)),
                    ),
                0,
            );
            const actualDamping =
                (4 * Math.PI * rows.joints[offset + 56] * rows.joints[offset + 57]) / mobility;
            expect(actualDamping).toBeCloseTo(s ** 4.5, 6);
            scaled(j.hertz, 0.01, s ** -0.5);
        }
    });
