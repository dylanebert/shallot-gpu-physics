import type { StepShapeDef } from "box3d-oracle/bin/step.ts";
import type { MenagerieGeometry } from "../src/menagerie-geometry";

export function menagerieSceneShapes(
    model: readonly { geometries: readonly MenagerieGeometry[] }[],
    friction: number,
): StepShapeDef[] {
    return model.flatMap(({ geometries }, i) =>
        geometries.map((g) => {
            const shape = { body: i + 1, friction, categoryBits: 2n, maskBits: 3n };
            if (g.kind === "capsule")
                return { ...shape, kind: "capsule", center1: g.a, center2: g.b, radius: g.radius };
            return { ...shape, ...g };
        }),
    );
}
