import { expect, test } from "bun:test";
import { createApp, GlobalTransform, Transform, type World } from "@dylanebert/shallot";
import { applyForceToCenter } from "@dylanebert/shallot/standard/physics";
import {
    applyBerkeleyHumanoidTargets,
    BERKELEY_HOME,
    BerkeleyHumanoidPlugin,
    berkeleyModel,
    spawnBerkeleyHumanoid,
} from "../src/berkeley";
import { applyGo1Targets, GO1_HOME, Go1Plugin, go1Model, spawnGo1 } from "../src/go1";
import { qmul, rotate } from "../src/humanoid-rows";
import type { MenagerieGeometry } from "../src/menagerie-geometry";

// Box3D's B3_LINEAR_SLOP: 5 mm at meter scale.
const slop = 0.005;

function interval(world: World, entity: number, shapes: readonly MenagerieGeometry[], axis: 0 | 1) {
    const { translation, rotation } = world.storage(GlobalTransform);
    const q = [
        rotation.x.get(entity),
        rotation.y.get(entity),
        rotation.z.get(entity),
        rotation.w.get(entity),
    ];
    const offset = (axis === 0 ? translation.x : translation.y).get(entity);
    let min = Infinity;
    let max = -Infinity;
    for (const shape of shapes) {
        const points =
            shape.kind === "hull"
                ? shape.points
                : shape.kind === "capsule"
                  ? [shape.a, shape.b]
                  : [shape.center];
        const radius =
            shape.kind === "box"
                ? shape.halfExtents.reduce((sum, extent, i) => {
                      const basis = [0, 0, 0];
                      basis[i] = extent;
                      return sum + Math.abs(rotate(qmul(q, shape.rotation), basis)[axis]);
                  }, 0)
                : "radius" in shape
                  ? shape.radius
                  : 0;
        for (const p of points) {
            const x = offset + rotate(q, p)[axis];
            min = Math.min(min, x - radius);
            max = Math.max(max, x + radius);
        }
    }
    return { min, max };
}

test("Berkeley lands on the deck without passing through it", async () => {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [BerkeleyHumanoidPlugin],
        setup(world) {
            entities = spawnBerkeleyHumanoid(world);
        },
    });
    try {
        const model = berkeleyModel();
        let lowest = Infinity;
        let highestTrunkBottom = -Infinity;
        for (let step = 1; step <= 220; step++) {
            applyBerkeleyHumanoidTargets(app.world, entities, BERKELEY_HOME);
            app.world.tick();
            // Home targets tip the trunk onto the deck before step 100 (60 Hz).
            if (step >= 100) {
                for (const [i, body] of model.entries()) {
                    const bottom = interval(app.world, entities[i + 1], body.geometries, 1).min;
                    lowest = Math.min(lowest, bottom);
                    if (i === 0) highestTrunkBottom = Math.max(highestTrunkBottom, bottom);
                }
            }
        }
        expect(lowest).toBeGreaterThanOrEqual(-slop);
        expect(highestTrunkBottom).toBeLessThanOrEqual(slop);
    } finally {
        await app.dispose();
    }
});

test("two Go1s meet trunk to trunk without crossing", async () => {
    const racers: number[][] = [];
    const model = go1Model();
    const app = await createApp({
        defaults: false,
        plugins: [Go1Plugin],
        setup(world) {
            for (const direction of [1, -1]) {
                const entities = spawnGo1(world);
                if (racers.length) world.destroy(entities[0]); // Both racers use the same deck.
                racers.push(entities);
                for (const [i, body] of model.entries()) {
                    const [x, y, z] = body.position;
                    const q = direction === 1 ? body.rotation : qmul([0, 1, 0, 0], body.rotation);
                    const t = world.storage(Transform);
                    t.translation.set(entities[i + 1], direction * (x - 0.4), y, direction * z);
                    t.rotation.set(entities[i + 1], ...q);
                }
            }
        },
    });
    try {
        const { translation, linearVelocity } = app.world.storage(GlobalTransform);
        const [left, right] = racers;
        let rootGap = Infinity;
        for (let step = 0; step < 60; step++) {
            for (const [i, entities] of racers.entries()) {
                applyGo1Targets(app.world, entities, GO1_HOME);
                // Tow at walking speed without overriding the contact solver's velocities.
                for (const [j, body] of model.entries()) {
                    const entity = entities[j + 1];
                    const error = (i === 0 ? 1 : -1) - linearVelocity.x.get(entity);
                    applyForceToCenter(app.world, entity, {
                        x: body.mass * 16 * error,
                        y: 0,
                        z: 0,
                    });
                }
            }
            app.world.tick();
            rootGap = Math.min(rootGap, translation.x.get(right[1]) - translation.x.get(left[1]));
        }
        // Facing trunks meet across the course axis, with at most one slop of overlap.
        const trunk = model[0].geometries;
        const gap =
            interval(app.world, right[1], trunk, 0).min -
            interval(app.world, left[1], trunk, 0).max;
        expect(rootGap).toBeGreaterThan(0);
        expect(gap).toBeGreaterThanOrEqual(-slop);
        expect(gap).toBeLessThanOrEqual(slop);
    } finally {
        await app.dispose();
    }
});
