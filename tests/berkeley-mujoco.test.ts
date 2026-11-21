import { expect, test } from "bun:test";
import { berkeleyModel } from "../src/berkeley-rows";
import { MIN_PRINCIPAL_MOMENT } from "../src/humanoid-rows";
import compiled from "./fixtures/berkeley-mujoco.json";

// Independent wxyz rotation matrix, mapping principal or box coordinates into MJCF body axes.
function matrix([w, x, y, z]: number[]) {
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
}
const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0);

test("Berkeley mass, COM and inertia match compiled MuJoCo with the Box3D floor and rotor", () => {
    const model = berkeleyModel();
    expect(model.map((b) => b.name)).toEqual(compiled.bodies.map((b) => b.name));
    for (const [i, ref] of compiled.bodies.entries()) {
        const actual = model[i];
        const principal = matrix(ref.quaternion);
        const box = ref.box ? matrix(ref.box.quaternion) : matrix([1, 0, 0, 0]);
        // The port frames each foot at its collision box center and axes.
        const axes = box[0].map((_, j) => box.map((row) => row[j]));
        const center = ref.center.map((x, j) => x - (ref.box?.center[j] ?? 0));
        const moments = axes.map((axis) =>
            principal[0].map((_, j) =>
                dot(
                    axis,
                    principal.map((row) => row[j]),
                ),
            ),
        );
        const hinge = ref.hinge;
        expect(actual.mass).toBeCloseTo(ref.mass, 12);
        for (const [row, axis] of axes.entries()) {
            expect(actual.center[row]).toBeCloseTo(dot(axis, center), 12);
            for (const [col, other] of axes.entries()) {
                // Box3D floors the raw MuJoCo moments before adding the child-axis rotor.
                const inertia = ref.moments.reduce(
                    (sum, m, k) =>
                        sum + moments[row][k] * Math.max(m, MIN_PRINCIPAL_MOMENT) * moments[col][k],
                    0,
                );
                const rotor = hinge
                    ? hinge.armature * dot(axis, hinge.axis) * dot(other, hinge.axis)
                    : 0;
                expect(actual.inertia[row][col]).toBeCloseTo(inertia + rotor, 12);
            }
        }
    }
});
