import { BODY_FLOATS, JOINT_FLOATS, type SceneRows } from "./scene";

/** Playground cartpole in y-up coordinates (MuJoCo z maps to y).
 * Capsule endpoints are one meter apart. Connected bodies do not collide. */
export const cartpole = {
    gravity: [0, -9.81, 0] as const,
    angle: 0,
    cartHalfExtents: [0.2, 0.1, 0.15] as const,
    poleRadius: 0.045,
    limit: 1.8,
    cartMass: 1,
    poleMass: 0.1,
};

export function cartpoleRows(): SceneRows {
    const bodies = new Float32Array(3 * BODY_FLOATS);
    const joints = new Float32Array(2 * JOINT_FLOATS);
    // Box3D gives a joint to a static body the last free color, 22, and a dynamic pair the first.
    const colors = [22, 0];
    for (let body = 0; body < 3; body++) {
        const o = body * BODY_FLOATS;
        bodies[o + 7] = 1;
        bodies[o + 23] = 1;
        if (body === 0) continue;
        const pole = body === 2;
        bodies[o] = pole ? -0.5 * Math.sin(cartpole.angle) : 0;
        bodies[o + 1] = 1 + (pole ? 0.5 * Math.cos(cartpole.angle) : 0);
        bodies[o + 6] = pole ? Math.sin(cartpole.angle / 2) : 0;
        bodies[o + 7] = pole ? Math.cos(cartpole.angle / 2) : 1;
        // The origin, which Box3D stores; each center of mass is at its origin.
        bodies.copyWithin(o + 60, o, o + 3);
        const mass = pole ? cartpole.poleMass : cartpole.cartMass;
        bodies[o + 24] = 1 / mass;
        if (pole) {
            const r = cartpole.poleRadius;
            const cm = mass / (1 + (4 * r) / 3),
                sm = mass - cm;
            const transverse =
                (cm * (3 * r * r + 1)) / 12 + 0.4 * sm * r * r + 0.125 * sm * (3 * r + 2);
            const axial = 0.5 * cm * r * r + 0.4 * sm * r * r;
            bodies[o + 40] = bodies[o + 50] = 1 / transverse;
            bodies[o + 45] = 1 / axial;
        } else {
            const [x, y, z] = cartpole.cartHalfExtents;
            bodies[o + 40] = 3 / (mass * (y * y + z * z));
            bodies[o + 45] = 3 / (mass * (x * x + z * z));
            bodies[o + 50] = 3 / (mass * (x * x + y * y));
        }
    }
    const ids = new Uint32Array(joints.buffer);
    for (let j = 0; j < 2; j++) {
        const o = j * JOINT_FLOATS;
        ids.set([j, j + 1, j, colors[j]], o);
        if (j === 0) {
            joints[o + 5] = 1;
            joints[o + 59] = 1;
            joints[o + 60] = -cartpole.limit;
            joints[o + 61] = cartpole.limit;
        } else joints[o + 9] = -0.5;
        joints[o + 15] = 1;
        joints[o + 19] = 1;
    }
    return {
        gravity: cartpole.gravity,
        bodyCount: 3,
        jointCount: 2,
        bodies,
        joints,
        colors: [0, 22],
        contacts: new Uint32Array(0),
        shapes: new Float32Array(0),
        contactColors: [],
    };
}
