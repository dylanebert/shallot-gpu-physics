import {
    Body,
    BodyType,
    Hulls,
    PrismaticJoint,
    RevoluteJoint,
    Shape,
    ShapeKind,
    Transform,
    type World,
} from "@dylanebert/shallot";

import { PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import { cartpole } from "./cartpole-rows";

export * from "./cartpole-rows";

/** The public-API reference scene. Body order is ground, cart, pole. */
export function spawnCartpole(world: World): number[] {
    const [x, y, z] = cartpole.gravity;
    world.resource(PhysicsWorldDefinition).gravity = { x, y, z };
    const ground = world.create();
    world.add(ground, Body);
    const cart = world.create();
    world.add(cart, Transform, { translation: [0, 1, 0] });
    world.add(cart, Body, { type: BodyType.Dynamic, enableSleep: 0 });
    world.add(cart, Shape, {
        geometry: world
            .resource(Hulls)
            .add({ name: "cart", halfExtents: cartpole.cartHalfExtents }),
        density: cartpole.cartMass / (8 * 0.2 * 0.1 * 0.15),
    });
    const pole = world.create();
    world.add(pole, Transform, {
        translation: [-0.5 * Math.sin(cartpole.angle), 1 + 0.5 * Math.cos(cartpole.angle), 0],
        rotation: [0, 0, Math.sin(cartpole.angle / 2), Math.cos(cartpole.angle / 2)],
    });
    world.add(pole, Body, { type: BodyType.Dynamic, enableSleep: 0 });
    world.add(pole, Shape, {
        kind: ShapeKind.Capsule,
        capsuleCenter1: [0, -0.5, 0],
        capsuleCenter2: [0, 0.5, 0],
        radius: cartpole.poleRadius,
        density:
            cartpole.poleMass /
            (Math.PI * cartpole.poleRadius ** 2 * (1 + (4 * cartpole.poleRadius) / 3)),
    });
    world.add(world.create(), PrismaticJoint, {
        a: ground,
        b: cart,
        localAnchorA: [0, 1, 0],
        enableLimit: 1,
        lowerTranslation: -cartpole.limit,
        upperTranslation: cartpole.limit,
    });
    world.add(world.create(), RevoluteJoint, { a: cart, b: pole, localAnchorB: [0, -0.5, 0] });
    return [ground, cart, pole];
}
