import { expect, test } from "bun:test";
import { humanoidModel, parts } from "../src/humanoid";

// humanoid.xml at d59156e0: body-class <joint armature=".01">, inherited
// by all 21 hinges (big_joint and big_stiff_joint do not override it).
test("each MJCF hinge contributes its rotor inertia on the child axis before inversion", () => {
    const withArmature = humanoidModel();
    const saved = parts.map((part) => part.hinges.map((hinge) => hinge.armature));
    let withoutArmature: ReturnType<typeof humanoidModel>;
    try {
        for (const part of parts) for (const hinge of part.hinges) hinge.armature = 0;
        withoutArmature = humanoidModel();
    } finally {
        parts.forEach((part, p) => {
            part.hinges.forEach((hinge, h) => {
                hinge.armature = saved[p][h];
            });
        });
    }
    let hinges = 0;
    const entries = [
        [0, 0],
        [0, 1],
        [0, 2],
        [1, 1],
        [1, 2],
        [2, 2],
    ];
    parts.forEach((part, p) => {
        const body = withArmature.bodies[p + 1];
        const bare = withoutArmature.bodies[p + 1];
        const delta = Array(6).fill(0);
        for (const hinge of part.hinges) {
            hinges++;
            expect(hinge.armature).toBe(0.01);
            const length = Math.hypot(...hinge.axis);
            entries.forEach(([i, j], k) => {
                delta[k] += (0.01 * hinge.axis[i] * hinge.axis[j]) / (length * length);
            });
        }
        delta.forEach((value, k) => {
            expect(body.inertia[k] - bare.inertia[k]).toBeCloseTo(value, 7);
        });
        const [xx, xy, xz, yy, yz, zz] = body.inertia;
        const matrix = [
            [xx, xy, xz],
            [xy, yy, yz],
            [xz, yz, zz],
        ];
        for (let i = 0; i < 3; i++)
            for (let j = 0; j < 3; j++) {
                const product = matrix[i].reduce(
                    (sum, x, k) => sum + x * body.inverseInertia[k][j],
                    0,
                );
                expect(product).toBeCloseTo(i === j ? 1 : 0, 5);
            }
        expect(body.mass).toBe(bare.mass);
        expect(body.center).toEqual(bare.center);
    });
    expect(hinges).toBe(21);
});
