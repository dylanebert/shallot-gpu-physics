import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { setLinearVelocity } from "@dylanebert/shallot/standard/physics";
import { Go1Plugin, spawnGo1 } from "../src";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, GO1_FOOT, go1Model, go1Rows, rotate } from "../src/rows";

// Largest downward frame secant crossing from above the speculative band to
// >20 mm penetration, in eight seed-0 v2 Go1 episodes at 60 Hz: 8.12759 m/s.
const strikeSpeed = 8.12759;
const clearance = 0.021;
const calves = go1Model().flatMap((body, i) => (body.name.endsWith("calf") ? [i + 1] : []));

test("Go1 strike penetrates no more than 2 cm in one race frame", async () => {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [Go1Plugin],
        setup(world) {
            entities = spawnGo1(world);
        },
    });
    try {
        const { world } = app;
        world.tick();
        const t = world.storage(Transform);
        const feet = calves.map((i) => entities[i]);
        const lowest = () =>
            Math.min(
                ...feet.map((e) => {
                    const q = [
                        t.rotation.x.get(e),
                        t.rotation.y.get(e),
                        t.rotation.z.get(e),
                        t.rotation.w.get(e),
                    ];
                    return (
                        t.translation.y.get(e) +
                        rotate(q, [...GO1_FOOT.center])[1] -
                        GO1_FOOT.radius
                    );
                }),
            );
        const rise = clearance - lowest();
        for (const e of entities.slice(1)) {
            t.translation.y.set(e, t.translation.y.get(e) + rise);
            setLinearVelocity(world, e, { x: 0, y: -strikeSpeed, z: 0 });
        }
        world.tick();
        const penetration = -lowest();
        console.log(`Go1 strike (standard): ${(1000 * penetration).toFixed(2)} mm`);
        expect(penetration).toBeLessThanOrEqual(0.02);
    } finally {
        app.dispose();
    }
});

test.skipIf(!cudaAvailable())(
    "Go1 CUDA strike penetrates no more than 2 cm in one race frame",
    () => {
        const scene = go1Rows();
        const lowest = (rows: Float32Array) =>
            Math.min(
                ...calves.map((i) => {
                    const offset = i * BODY_FLOATS;
                    const q = Array.from(rows.subarray(offset + 4, offset + 8));
                    return rows[offset + 61] + rotate(q, [...GO1_FOOT.center])[1] - GO1_FOOT.radius;
                }),
            );
        const rise = clearance - lowest(scene.bodies);
        for (let i = 1; i < scene.bodyCount; i++) {
            const offset = i * BODY_FLOATS;
            scene.bodies[offset + 1] += rise;
            scene.bodies[offset + 61] += rise;
            scene.bodies[offset + 9] = -strikeSpeed;
        }
        const batch = new CudaRagdollBatch(1, scene);
        try {
            batch.step();
            const penetration = -lowest(new Float32Array(batch.bodyRows().buffer));
            console.log(`Go1 strike (CUDA): ${(1000 * penetration).toFixed(2)} mm`);
            expect(penetration).toBeLessThanOrEqual(0.02);
        } finally {
            batch.dispose();
        }
    },
    5_000,
);
