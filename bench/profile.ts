import { createApp, StandardPhysicsPlugin } from "@dylanebert/shallot";
import { PhysicsWorldDefinition, StepPhysicsSystem } from "@dylanebert/shallot/standard/physics";
import { spawnCartpole, spawnRagdoll } from "../src";

const median = (values: number[]) =>
    values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)]!;

/** Separate diagnostic: never enables recordSink in throughput measurements. */
export async function profileScene(scene: string, steps: number) {
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            (scene === "cartpole" ? spawnCartpole : spawnRagdoll)(world);
        },
    });
    try {
        for (const system of StandardPhysicsPlugin.systems!) {
            if (system === StepPhysicsSystem) break;
            system.update?.(app.world);
        }
        const initial = app.world.snapshot();
        const tick = () => {
            for (let i = 0; i < steps; i++) app.world.tick();
        };
        let totals: Record<string, number> = {};
        const sink = (name: string, measurement: Readonly<Float64Array>) => {
            totals[name] = (totals[name] ?? 0) + measurement[1]!;
        };
        const observations: Record<string, number[]> = {};
        for (let sample = -2; sample < 5; sample++) {
            for (const profiled of [false, true]) {
                app.world.restore(initial);
                Bun.gc(true);
                totals = {};
                app.world.recordSink = profiled ? sink : undefined;
                const start = performance.now();
                tick();
                const elapsed = performance.now() - start;
                if (sample < 0) continue;
                const values: Record<string, number> = profiled
                    ? {
                          profiledTickUs: (elapsed * 1000) / steps,
                          physicsStepSystemUs: (totals["StandardPhysics/step"]! * 1000) / steps,
                          restOfTickUs:
                              ((elapsed - totals["StandardPhysics/step"]!) * 1000) / steps,
                          kernelPairsCollideSolveSensorsUs:
                              (["pairs", "collide", "solve", "sensors"].reduce(
                                  (sum, key) => sum + (totals[`StandardPhysics/step/${key}`] ?? 0),
                                  0,
                              ) *
                                  1000) /
                              steps,
                          ...Object.fromEntries(
                              Object.entries(totals)
                                  .filter(([key]) => key.split("/").length === 2)
                                  .map(([key, ms]) => [key, (ms * 1000) / steps]),
                          ),
                      }
                    : { plainTickUs: (elapsed * 1000) / steps };
                for (const [key, value] of Object.entries(values))
                    (observations[key] ??= []).push(value);
            }
        }
        return {
            scene,
            rollouts: 5,
            ...Object.fromEntries(
                Object.entries(observations).map(([key, values]) => [key, median(values)]),
            ),
        } as {
            scene: string;
            rollouts: number;
            plainTickUs: number;
            profiledTickUs: number;
            physicsStepSystemUs: number;
            kernelPairsCollideSolveSensorsUs: number;
        };
    } finally {
        app.dispose();
    }
}
