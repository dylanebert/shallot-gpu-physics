import {
    Body,
    BodyType,
    Hulls,
    PrismaticJoint,
    RevoluteJoint,
    Shape,
    Transform,
    type World,
} from "@dylanebert/shallot";

import { BODY_FLOATS, colorJoints, JOINT_FLOATS, type SceneRows } from "./scene";

/** Meters, kg; the pole's bottom hinge is at the cart center, two meters up.
 * Connected bodies do not collide. The static ground has no shape: this scene
 * exercises only joints, not contact response. */
export const cartpole = {
    angle: 0.1,
    cartHalfExtents: [0.5, 0.25, 0.25] as const,
    poleHalfExtents: [0.05, 1, 0.05] as const,
    cartMass: 1,
    poleMass: 0.1,
};

/** The public-API reference scene. Body order is ground, cart, pole. */
export function spawnCartpole(world: World): number[] {
    const ground = world.create();
    world.add(ground, Body);
    const cart = world.create();
    world.add(cart, Transform, { translation: [0, 2, 0] });
    world.add(cart, Body, { type: BodyType.Dynamic, enableSleep: 0 });
    world.add(cart, Shape, {
        geometry: world
            .resource(Hulls)
            .add({ name: "cart", halfExtents: cartpole.cartHalfExtents }),
        density: 4,
    });
    const pole = world.create();
    world.add(pole, Transform, {
        translation: [-Math.sin(cartpole.angle), 2 + Math.cos(cartpole.angle), 0],
        rotation: [0, 0, Math.sin(cartpole.angle / 2), Math.cos(cartpole.angle / 2)],
    });
    world.add(pole, Body, { type: BodyType.Dynamic, enableSleep: 0 });
    world.add(pole, Shape, {
        geometry: world
            .resource(Hulls)
            .add({ name: "pole", halfExtents: cartpole.poleHalfExtents }),
        density: 5,
    });
    world.add(world.create(), PrismaticJoint, { a: ground, b: cart, localAnchorA: [0, 2, 0] });
    world.add(world.create(), RevoluteJoint, { a: cart, b: pole, localAnchorB: [0, -1, 0] });
    return [ground, cart, pole];
}

export function cartpoleRows(): SceneRows {
    const bodies = new Float32Array(3 * BODY_FLOATS);
    const joints = new Float32Array(2 * JOINT_FLOATS);
    const colors = colorJoints(
        [
            [0, 1],
            [1, 2],
        ],
        new Set([1, 2]),
    );
    for (let body = 0; body < 3; body++) {
        const o = body * BODY_FLOATS;
        bodies[o + 7] = 1;
        bodies[o + 23] = 1;
        if (body === 0) continue;
        const pole = body === 2;
        bodies[o] = pole ? -Math.sin(cartpole.angle) : 0;
        bodies[o + 1] = 2 + (pole ? Math.cos(cartpole.angle) : 0);
        bodies[o + 6] = pole ? Math.sin(cartpole.angle / 2) : 0;
        bodies[o + 7] = pole ? Math.cos(cartpole.angle / 2) : 1;
        const mass = pole ? cartpole.poleMass : cartpole.cartMass;
        const [x, y, z] = pole ? cartpole.poleHalfExtents : cartpole.cartHalfExtents;
        bodies[o + 24] = 1 / mass;
        bodies[o + 40] = 3 / (mass * (y * y + z * z));
        bodies[o + 45] = 3 / (mass * (x * x + z * z));
        bodies[o + 50] = 3 / (mass * (x * x + y * y));
    }
    const ids = new Uint32Array(joints.buffer);
    for (let j = 0; j < 2; j++) {
        const o = j * JOINT_FLOATS;
        ids.set([j, j + 1, j, colors[j]], o);
        if (j === 0) joints[o + 5] = 2;
        else joints[o + 9] = -1;
        joints[o + 15] = 1;
        joints[o + 19] = 1;
    }
    return {
        bodyCount: 3,
        jointCount: 2,
        bodies,
        joints,
        colors,
        contacts: new Uint32Array(0),
        contactColors: [],
    };
}
