import { expect, test } from "bun:test";
import { MIN_PRINCIPAL_MOMENT } from "../src/humanoid-rows";
import { op3Model } from "../src/op3-rows";
import compiled from "./fixtures/op3-mujoco.json";

for (const scale of [1, 1.83]) {
    test(`OP3 ${scale}x mass, COM and floored inertia agree with compiled MuJoCo`, () => {
        const model = op3Model(scale);
        expect(model.map((body) => body.name)).toEqual(compiled.bodies.map((body) => body.name));
        for (const [i, ref] of compiled.bodies.entries()) {
            const actual = model[i];
            const [w, x, y, z] = ref.quaternion;
            const frame = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ];
            expect(actual.mass).toBeCloseTo(ref.mass * scale ** 3, 12);
            for (let row = 0; row < 3; row++) {
                expect(actual.center[row]).toBeCloseTo(ref.center[row] * scale, 12);
                for (let col = 0; col < 3; col++) {
                    const tensor = ref.moments.reduce(
                        (sum, m, k) =>
                            sum + frame[row][k] * Math.max(m, MIN_PRINCIPAL_MOMENT) * frame[col][k],
                        0,
                    );
                    const armature = ref.axis ? 0.045 * ref.axis[row] * ref.axis[col] : 0;
                    expect(actual.inertia[row][col]).toBeCloseTo(
                        (tensor + armature) * scale ** 5,
                        12,
                    );
                }
            }
        }
    });
}
