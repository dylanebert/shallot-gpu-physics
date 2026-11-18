import { expect, test } from "bun:test";
import { Transform } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { applyGo1Targets, GO1_HOME, Go1Batch, Go1Plugin, go1Model, spawnGo1 } from "../src";
import { go1Torques } from "../src/go1";
import { rotate } from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";

async function checkUnsaturatedGains(device: GPUDevice, batch: Go1Batch) {
    // Playground d59156e0: go1/joystick.py default_config sets Kp=35 and Kd=.5;
    // go1/base.py installs Kp on the actuator and Kd on the hinge's DOF.
    // FR calf at its -1.8 rad home pose, with only that hinge moving. The target
    // -1.6 rad is in range and yields 7 N m before passive terms, below 35.55.
    const model = go1Model();
    const parent = 3 * BODY_FLOATS,
        calf = 4 * BODY_FLOATS;
    const axis = rotate(model[2].rotation, [0, 1, 0]);
    const speed = 1.25;
    const rates = model.map(() => [0, 0, 0] as [number, number, number]);
    rates[3] = axis.map((x) => x * speed) as [number, number, number];
    const targets = Float32Array.from(GO1_HOME);
    targets[2] = -1.6;
    batch.reset();
    const rows = await batch.values();
    rows.set(rates[3], calf + 12);
    device.queue.writeBuffer(batch.bodies, 0, rows);
    device.queue.writeBuffer(batch.targets, 0, targets);
    const encoder = device.createCommandEncoder();
    batch.encodeTargets(encoder);
    device.queue.submit([encoder.finish()]);
    const gpu = await batch.values();
    const cpu = go1Torques(
        model.map((b) => b.rotation),
        rates,
        targets,
    );
    // The port applies a frame-average, not the instantaneous PD torque. Undo
    // the independent exponential average and the 1 N m sliding loss to recover
    // the applied PD torque at frame start, which must be kp*error - kd*speed.
    const mobility = rows[parent + 45] + rows[calf + 45]; // Both hinge axes are local +Y.
    const decay = (0.5 * mobility) / 60;
    const average = -Math.expm1(-decay) / decay;
    const expected = 35 * (targets[2] - -1.8) - 0.5 * speed;
    for (const torque of [gpu.subarray(calf + 56, calf + 59), cpu[3]]) {
        const axial = axis.reduce((sum, x, k) => sum + x * torque[k], 0);
        expect(Math.abs(axial / average + 1 - expected)).toBeLessThan(1e-4);
    }
}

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
        await checkUnsaturatedGains(device, batch);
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
