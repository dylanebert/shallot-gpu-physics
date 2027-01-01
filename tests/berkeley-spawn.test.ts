import { expect, test } from "bun:test";
import { createApp, RevoluteJoint, Shape } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import {
    BerkeleyHumanoidPlugin,
    berkeleyModel,
    berkeleyRows,
    spawnBerkeleyHumanoid,
} from "../src/berkeley";
import { MIN_PRINCIPAL_MOMENT } from "../src/humanoid-rows";
import { JOINT_FLOATS } from "../src/scene";

test("spawned Berkeley Humanoid installs MJCF mass and armature", async () => {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [BerkeleyHumanoidPlugin],
        setup(world) {
            entities = spawnBerkeleyHumanoid(world);
        },
    });
    try {
        app.world.tick();
        const shapes = app.world.storage(Shape);
        const counts = new Map<number, number>();
        for (const shape of app.world.query([Shape])) {
            const body = shapes.body.get(shape) || shape;
            const ground = body === entities[0];
            expect(entities).toContain(body);
            expect(shapes.filterCategoryLow.get(shape)).toBe(ground ? 1 : 2);
            expect(shapes.filterMaskLow.get(shape)).toBe(ground ? 2 : 3);
            counts.set(body, (counts.get(body) ?? 0) + 1);
        }
        expect(counts.get(entities[0])).toBe(1);
        expect(entities.slice(1).map((body) => counts.get(body) ?? 0)).toEqual(
            berkeleyModel().map((body) => body.geometries.length),
        );
        const { joints } = berkeleyRows();
        const storage = app.world.storage(RevoluteJoint);
        const seen = new Set<number>();
        for (const entity of app.world.query([RevoluteJoint])) {
            const i = entities.indexOf(storage.b.get(entity)) - 2;
            expect(i).toBeGreaterThanOrEqual(0);
            expect(i).toBeLessThan(12);
            seen.add(i);
            const j = i * JOINT_FLOATS;
            expect(storage.enableLimit.get(entity)).toBe(1);
            expect(storage.lowerAngle.get(entity)).toBe(joints[j + 60]);
            expect(storage.upperAngle.get(entity)).toBe(joints[j + 61]);
            expect(storage.enableSpring.get(entity)).toBe(1);
            expect(storage.hertz.get(entity)).toBe(joints[j + 56]);
            expect(storage.dampingRatio.get(entity)).toBe(joints[j + 57]);
            expect(storage.enableMotor.get(entity)).toBe(1);
            expect(storage.motorSpeed.get(entity)).toBe(0);
            expect(storage.maxMotorTorque.get(entity)).toBe(joints[j + 58]);
        }
        expect(seen.size).toBe(12);
        const expectedMass = [
            5.37812, 0.797, 0.897, 2.689, 0.35, 0.0993228, 0.507, 0.797, 0.897, 2.689, 0.35,
            0.0993223, 0.507,
        ];
        // The shank and ankle-pitch entries include the Box3D principal-moment floor.
        const expectedTrace = [
            0.0900564 + 0.0815619 + 0.0530251,
            0.00165598 + 0.00124847 + 0.000774206 + 0.0056,
            0.0018904 + 0.0014613 + 0.000923049 + 0.0056,
            0.0191406 + 0.0181903 + 0.00583016 + 0.007614,
            0.00161117 + 0.00159463 + MIN_PRINCIPAL_MOMENT + 0.0056,
            3 * MIN_PRINCIPAL_MOMENT + 0.0056,
            0.00109422 + 0.000978734 + 0.000375399 + 0.0004941,
            0.00165632 + 0.00124845 + 0.000774613 + 0.0056,
            0.00189204 + 0.00146613 + 0.000918492 + 0.0056,
            0.0191386 + 0.0181883 + 0.00582996 + 0.007614,
            0.00161117 + 0.00159463 + MIN_PRINCIPAL_MOMENT + 0.0056,
            3 * MIN_PRINCIPAL_MOMENT + 0.0056,
            0.00109488 + 0.000978788 + 0.000376011 + 0.0004941,
        ];
        for (const [i, e] of entities.slice(1).entries()) {
            const mass = getMassData(app.world, e)!;
            expect(Math.abs(mass.mass - expectedMass[i])).toBeLessThan(1e-6);
            expect(
                Math.abs(
                    mass.inertia.cx.x + mass.inertia.cy.y + mass.inertia.cz.z - expectedTrace[i],
                ),
            ).toBeLessThan(1e-6);
        }
    } finally {
        app.dispose();
    }
});
