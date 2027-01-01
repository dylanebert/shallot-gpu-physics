import { expect, test } from "bun:test";
import { createApp, RevoluteJoint, Shape } from "@dylanebert/shallot";
import { Op3Plugin, op3Model, spawnOp3 } from "../src/op3";

test("a spawned OP3 lets distinct links collide and leaves its joints unlimited", async () => {
    const scale = 1.83;
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [Op3Plugin],
        setup(world) {
            entities = spawnOp3(world, scale);
        },
    });
    const { world } = app;
    const model = op3Model(scale);
    try {
        const joints = world.storage(RevoluteJoint);
        const shapes = world.storage(Shape);
        const colliders = [...world.query([Shape])];
        const parents = colliders.map((e) => shapes.body.get(e) || e);
        expect(parents.toSorted((a, b) => a - b)).toEqual(
            [
                entities[0],
                ...model.flatMap((b, i) => b.geometries.map(() => entities[i + 1])),
            ].toSorted((a, b) => a - b),
        );
        // Shape masks allow distinct bodies to collide. Joints and explicit exclusions
        // filter body pairs separately.
        for (const [i, a] of colliders.entries())
            for (let j = i + 1; j < colliders.length; j++) {
                if (parents[i] === parents[j]) continue;
                const b = colliders[j];
                expect(shapes.filterCategoryLow.get(a) & shapes.filterMaskLow.get(b)).not.toBe(0);
                expect(shapes.filterCategoryLow.get(b) & shapes.filterMaskLow.get(a)).not.toBe(0);
            }
        const revolutes = [...world.query([RevoluteJoint])];
        expect(revolutes.length).toBe(20);
        for (const e of revolutes) expect(joints.enableLimit.get(e)).toBe(0);
    } finally {
        app.dispose();
    }
});
