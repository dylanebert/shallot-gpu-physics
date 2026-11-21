import type { StepScene } from "box3d-oracle/bin/step.ts";
import {
    BERKELEY_FLOOR_MATERIAL,
    BERKELEY_FRICTION,
    BERKELEY_GROUND_HALF_EXTENT,
    BERKELEY_JOINT_HERTZ,
    BERKELEY_SUB_STEP_COUNT,
    berkeleyFootHalfExtents,
    berkeleyJoints,
    berkeleyModel,
} from "../src/berkeley-rows";

export function berkeleyScene(): StepScene {
    const model = berkeleyModel();
    return {
        world: {
            gravity: [0, -9.81, 0],
            timeStep: 1 / 60,
            subStepCount: BERKELEY_SUB_STEP_COUNT,
            maxFrictionMaterial: BERKELEY_FLOOR_MATERIAL,
        },
        bodies: [
            { type: "static", position: [0, -1, 0], rotation: [0, 0, 0, 1] },
            ...model.map((b) => ({
                type: "dynamic" as const,
                position: b.position,
                rotation: b.rotation,
                massData: {
                    mass: b.mass,
                    center: b.center,
                    inertia: [
                        b.inertia[0][0],
                        b.inertia[0][1],
                        b.inertia[0][2],
                        b.inertia[1][1],
                        b.inertia[1][2],
                        b.inertia[2][2],
                    ] as [number, number, number, number, number, number],
                },
            })),
        ],
        shapes: [
            {
                body: 0,
                kind: "box",
                halfExtents: [BERKELEY_GROUND_HALF_EXTENT, 1, BERKELEY_GROUND_HALF_EXTENT],
                friction: BERKELEY_FRICTION,
                userMaterialId: BERKELEY_FLOOR_MATERIAL,
                categoryBits: 1n,
                maskBits: 2n,
            },
            ...model.flatMap((b, i) =>
                b.foot
                    ? [
                          {
                              body: i + 1,
                              kind: "box" as const,
                              halfExtents: berkeleyFootHalfExtents,
                              friction: 0,
                              categoryBits: 2n,
                              maskBits: 3n,
                          },
                      ]
                    : [],
            ),
        ],
        joints: berkeleyJoints(model).map((j) => ({
            kind: "revolute",
            bodyA: j.a,
            bodyB: j.b,
            localFrameA: { p: j.anchorA, q: j.frameA },
            localFrameB: { p: j.anchorB, q: j.frameB },
            enableLimit: true,
            lowerAngle: j.lower,
            upperAngle: j.upper,
            enableSpring: true,
            hertz: j.hertz,
            dampingRatio: j.dampingRatio,
            enableMotor: true,
            maxMotorTorque: j.maxMotorTorque,
            constraintHertz: BERKELEY_JOINT_HERTZ,
        })),
    };
}
