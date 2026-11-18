import { expect, test } from "bun:test";
import { Transform } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { applyGo1Targets, GO1_HOME, Go1Batch, Go1Plugin, spawnGo1 } from "../src";

test("one spawned Go1 installs MJCF mass and armature and agrees with the port", async () => {
    let entities: number[] = [];
    const app = await openGpuApp({
        defaults: false,
        plugins: [Go1Plugin, { name: "Go1 test", gpu: {} }],
        setup(world) {
            entities = spawnGo1(world);
        },
    });
    const device = app.world.gpu.device;
    device.pushErrorScope("validation");
    const batch = new Go1Batch(device, 1);
    try {
        for (let step = 0; step < 4; step++) {
            if (step > 0) {
                const targets = Float32Array.from(
                    GO1_HOME,
                    (q, i) => q + 0.02 * Math.sin(i + step),
                );
                applyGo1Targets(app.world, entities, targets);
                device.queue.writeBuffer(batch.targets, 0, targets);
            }
            app.world.tick();
            batch.step();
            const gpu = await batch.poses();
            const t = app.world.storage(Transform);
            for (const [i, e] of entities.entries()) {
                const p = [t.translation.x.get(e), t.translation.y.get(e), t.translation.z.get(e)];
                const q = [
                    t.rotation.x.get(e),
                    t.rotation.y.get(e),
                    t.rotation.z.get(e),
                    t.rotation.w.get(e),
                ];
                const { position, rotation } = gpu[i];
                const sign = q.reduce((s, x, j) => s + x * rotation[j], 0) < 0 ? -1 : 1;
                expect(Math.hypot(...p.map((x, j) => x - position[j]))).toBeLessThan(1e-3);
                expect(2 * Math.hypot(...q.map((x, j) => x - sign * rotation[j]))).toBeLessThan(
                    1e-3,
                );
            }
        }
        const validation = await device.popErrorScope();
        if (validation) throw new Error(validation.message);
        const expectedMass = [5.204, 0.68, 1.009, 0.195862];
        const expectedTrace = [
            0.0716565 + 0.0630105 + 0.0168101,
            0.000734064 + 0.000468438 + 0.000398719 + 0.005,
            0.00478717 + 0.00460903 + 0.000709268 + 0.005,
            0.00149767 + 0.00148468 + 0.0000358427 + 0.005,
        ];
        for (const [i, e] of entities.slice(1).entries()) {
            const mass = getMassData(app.world, e)!;
            const kind = i === 0 ? 0 : 1 + ((i - 1) % 3);
            expect(Math.abs(mass.mass - expectedMass[kind])).toBeLessThan(1e-6);
            expect(
                Math.abs(
                    mass.inertia.cx.x + mass.inertia.cy.y + mass.inertia.cz.z - expectedTrace[kind],
                ),
            ).toBeLessThan(1e-6);
        }
    } finally {
        batch.dispose();
        app.dispose();
    }
}, 60_000);
