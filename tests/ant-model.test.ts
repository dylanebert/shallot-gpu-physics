import { expect, test } from "bun:test";
import { ANT_GROUND_HALF_EXTENT, antModel, antRows, antScale } from "../src/ant-rows";
import { conjugate, invert, qmul, rotate, twistAngle } from "../src/humanoid-rows";
import { JOINT_FLOATS } from "../src/scene";
import mujoco from "./fixtures/brax-ant-mujoco.json";

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const scaled = (actual: number, original: number, factor: number): void => {
    expect(actual).toBeCloseTo(original * factor, 12);
};

const hingeAxis = (i: number): [number, number, number] =>
    i % 2 ? [i % 4 === 1 ? -Math.SQRT1_2 : Math.SQRT1_2, Math.SQRT1_2, 0] : [0, 0, 1];

const basis = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
] as const;

// MJCF body order, with the four fixed auxiliary bodies merged into the
// torso. In ant.xml their origins and orientations coincide with the torso's.
const bodyIds = [[1, 2, 5, 8, 11], [3], [4], [6], [7], [9], [10], [12], [13]];

for (const s of [1, 0.585]) {
    test(`Ant at ${s}: contact speed scales like velocity`, () => {
        expect(antScale(s).contactSpeed).toBeCloseTo(3 * s ** 0.5, 12);
    });

    test(`Ant at ${s}: rows carry the scaled contact speed`, () => {
        expect(antRows(s).contactSpeed).toBeCloseTo(3 * s ** 0.5, 12);
    });

    test(`Ant at ${s}: compiled MuJoCo mass, COM and inertia with the link moment floor and isotropic rotors`, () => {
        const { bodies } = antModel(s);
        expect(bodies).toHaveLength(bodyIds.length);
        for (const [i, ids] of bodyIds.entries()) {
            const parts = mujoco.bodies.filter((part) => ids.includes(part.id));
            const mass = parts.reduce((sum, part) => sum + part.mass, 0);
            const center = basis.map(
                (_, k) => parts.reduce((sum, part) => sum + part.mass * part.ipos[k], 0) / mass,
            );
            const body = bodies[i];
            scaled(body.mass, mass, s ** 3);
            for (const [k, x] of center.entries()) scaled(body.center[k], x, s);

            // Transform the compiler's principal moments to body coordinates,
            // then translate each moment to the composite center of mass.
            const inertia = basis.map(() => [0, 0, 0]);
            for (const part of parts) {
                const [w, x, y, z] = part.iquat;
                const axes = basis.map((axis) => rotate([x, y, z, w], axis));
                // Named difference: Box3D floors each movable leg link's principal
                // moments at 2e-4 kg m² before scale and armature. The merged
                // torso already clears the floor; its fixed parts are unmodified.
                const moments = i === 0 ? part.inertia : part.inertia.map((m) => Math.max(m, 2e-4));
                const d = part.ipos.map((v, k) => v - center[k]);
                for (let r = 0; r < 3; r++) {
                    for (let c = 0; c < 3; c++) {
                        inertia[r][c] += axes.reduce(
                            (sum, axis, k) => sum + moments[k] * axis[r] * axis[c],
                            0,
                        );
                        inertia[r][c] += part.mass * ((r === c ? dot(d, d) : 0) - d[r] * d[c]);
                    }
                }
            }
            // Named difference: MuJoCo's armature acts only on the joint coordinate.
            // Box3D carries an isotropic rotor on both parent and child per hinge.
            const incidentHinges = i === 0 ? 4 : i % 2 === 1 ? 2 : 1;
            for (let r = 0; r < 3; r++)
                for (let c = 0; c < 3; c++)
                    scaled(
                        body.inertia[r][c],
                        inertia[r][c] + (r === c ? incidentHinges : 0),
                        s ** 5,
                    );
        }
    });

    test(`Ant at ${s}: MJCF limits, drive and scale`, () => {
        const reference = antModel();
        const model = antModel(s);
        const rows = antRows(s);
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
            for (const key of ["position", "foot"] as const)
                for (const [j, x] of (b[key] ?? []).entries()) scaled(x, r[key]![j], s);
        }
        for (const [i, j] of model.joints.entries()) {
            const ankle = i % 2;
            const axis = rotate(j.frameB, [0, 0, 1]);
            const expectedAxis = hingeAxis(i);
            expect(j.axis).toEqual(expectedAxis);
            expect(Math.hypot(...axis.map((x, k) => x - expectedAxis[k]))).toBeLessThan(1e-12);
            const offset = i * JOINT_FLOATS;
            const midpoint = twistAngle(qmul(conjugate(j.frameB), j.frameA));
            const [lo, hi] = !ankle ? [-30, 30] : i === 1 || i === 7 ? [30, 70] : [-70, -30];
            expect(((rows.joints[offset + 60] + midpoint) * 180) / Math.PI).toBeCloseTo(lo, 5);
            expect(((rows.joints[offset + 61] + midpoint) * 180) / Math.PI).toBeCloseTo(hi, 5);
            for (const [k, x] of j.anchorA.entries()) scaled(x, reference.joints[i].anchorA[k], s);
            // Named difference: approximate MuJoCo's joint damping with a Box3D
            // spring calibrated against both bodies' final rotor-loaded inertias.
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
}
