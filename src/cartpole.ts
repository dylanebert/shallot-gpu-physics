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
