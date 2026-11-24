import { expect, test } from "bun:test";
import { createApp, GlobalTransform, Shape } from "@dylanebert/shallot";
import {
    getAngularVelocity,
    getMassData,
    PhysicsWorldDefinition,
    setAngularVelocity,
    setLinearVelocity,
} from "@dylanebert/shallot/standard/physics";
import { Op3Plugin, releaseOp3Armature, spawnOp3 } from "../src";
import { rotate } from "../src/rows";

type V3 = [number, number, number];
const cross = (a: V3, b: V3): V3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
/** Total energy and angular momentum about the center of mass of a body's links. */
function measure(world: Parameters<typeof getMassData>[0], links: number[]) {
    const t = world.storage(GlobalTransform);
    let mass = 0;
    let energy = 0;
    const center: V3 = [0, 0, 0];
    const momentum: V3 = [0, 0, 0];
    const rows = links.map((e) => {
        const m = getMassData(world, e)!;
        const q = [
            t.rotation.x.get(e),
            t.rotation.y.get(e),
            t.rotation.z.get(e),
            t.rotation.w.get(e),
        ];
        const c = rotate(q, [m.center.x, m.center.y, m.center.z]);
        const p: V3 = [
            t.translation.x.get(e) + c[0],
            t.translation.y.get(e) + c[1],
            t.translation.z.get(e) + c[2],
        ];
        const v: V3 = [
            t.linearVelocity.x.get(e),
            t.linearVelocity.y.get(e),
            t.linearVelocity.z.get(e),
        ];
        const w = getAngularVelocity(world, e)!;
        const local = rotate([-q[0], -q[1], -q[2], q[3]], [w.x, w.y, w.z]);
        const { cx, cy, cz } = m.inertia;
        const spin = [0, 1, 2].map((r) => {
            const k = (["x", "y", "z"] as const)[r];
            return cx[k] * local[0] + cy[k] * local[1] + cz[k] * local[2];
        });
        energy +=
            0.5 * m.mass * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) +
            0.5 * (local[0] * spin[0] + local[1] * spin[1] + local[2] * spin[2]);
        mass += m.mass;
        for (let k = 0; k < 3; k++) {
            center[k] += m.mass * p[k];
            momentum[k] += m.mass * v[k];
        }
        return { mass: m.mass, p, v, spin: rotate(q, spin) };
    });
    const angular: V3 = [0, 0, 0];
    for (const { mass: m, p, v, spin } of rows) {
        const r = p.map((x, k) => x - center[k] / mass) as V3;
        const u = v.map((x, k) => x - momentum[k] / mass) as V3;
        const l = cross(r, u);
        for (let k = 0; k < 3; k++) angular[k] += m * l[k] + spin[k];
    }
    return { energy, angular: Math.hypot(...angular) };
}

test("released OP3 holds angular momentum without gaining energy in free fall", async () => {
    const scale = 1.83;
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [Op3Plugin],
        setup(world) {
            entities = spawnOp3(world, scale);
            world.destroy(entities[0]);
            const shape = world.storage(Shape);
            for (const e of entities.slice(1)) shape.filterMaskLow.set(e, 0);
            world.resource(PhysicsWorldDefinition).gravity = { x: 0, y: 0, z: 0 };
        },
    });
    try {
        const { world } = app;
        world.tick();
        releaseOp3Armature(world, entities, scale);
        const links = entities.slice(1);
        const t = world.storage(GlobalTransform);
        const w: V3 = [3, 1, 2];
        for (const e of links) {
            const m = getMassData(world, e)!;
            const q = [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ];
            const c = rotate(q, [m.center.x, m.center.y, m.center.z]);
            const [x, y, z] = cross(w, [
                t.translation.x.get(e) + c[0],
                t.translation.y.get(e) + c[1],
                t.translation.z.get(e) + c[2],
            ]);
            setAngularVelocity(world, e, { x: w[0], y: w[1], z: w[2] });
            setLinearVelocity(world, e, { x, y, z });
        }
        const initial = measure(world, links);
        let previous = initial.energy;
        for (let step = 1; step <= 60; step++) {
            world.tick();
            const current = measure(world, links);
            expect(current.energy, `step ${step}`).toBeLessThanOrEqual(
                previous + 1e-5 * initial.energy,
            );
            expect(Math.abs(current.angular - initial.angular), `step ${step}`).toBeLessThanOrEqual(
                0.01 * initial.angular,
            );
            previous = current.energy;
        }
    } finally {
        app.dispose();
    }
});
