import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { axisAngle, invert, principalInertia, qmul, rotate, UP } from "./humanoid-rows";
import {
    BODY_FLOATS,
    colorJoints,
    JOINT_FLOATS,
    type SceneRows,
    writeLocalInertiaMatrix,
} from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
const identity: Q4 = [0, 0, 0, 1];
export const ANT_ACTION_COUNT = 8;
export const ANT_GROUND_HALF_EXTENT = 256;
export const ANT_FRICTION = 1;
export const ANT_SUB_STEP_COUNT = 16;
export const ANT_JOINT_HERTZ = 240;

export function antScale(s: number) {
    if (!(s > 0 && Number.isFinite(s))) throw new Error("Invalid Ant scale");
    return {
        length: s,
        mass: s ** 3,
        inertia: s ** 5,
        armature: s ** 5,
        gear: 150 * s ** 4,
        damping: s ** 4.5,
        time: Math.sqrt(s),
        contactSpeed: 3 * Math.sqrt(s),
        linearVelocity: Math.sqrt(s),
        angularVelocity: 1 / Math.sqrt(s),
    };
}

// Brax 0.14.2 ant.xml: density 5, with massless sphere contacts on the ankles.
function capsule(end: V3, floor?: number) {
    const r = 0.08;
    const l = Math.hypot(...end);
    const cylinder = 5 * Math.PI * r * r * l;
    const caps = (20 / 3) * Math.PI * r ** 3;
    const axial = (cylinder / 2 + (2 / 5) * caps) * r * r;
    const transverse =
        cylinder * ((r * r) / 4 + (l * l) / 12) +
        caps * ((2 / 5) * r * r + (l * l) / 4 + (3 * l * r) / 8);
    return {
        mass: cylinder + caps,
        center: end.map((x) => x / 2) as V3,
        inertia: principalInertia(
            axisAngle([0, 0, 1], Math.atan2(end[1], end[0])),
            [axial, transverse, transverse],
            floor,
        ),
    };
}

const tensor = (diagonal: number, moment: number, axis: V3) =>
    axis.map((x, i) => axis.map((y, j) => moment * x * y + (i === j ? diagonal : 0)));
const diagonals: V3[] = [
    [0.2, 0.2, 0],
    [-0.2, 0.2, 0],
    [-0.2, -0.2, 0],
    [0.2, -0.2, 0],
];

export function antModel(scale = 1) {
    const units = antScale(scale);
    const length = (v: V3) => v.map((x) => x * units.length) as V3;
    const sphereMass = (20 / 3) * Math.PI * 0.25 ** 3;
    // MJCF fixed aux bodies move rigidly with the torso. Merge their geoms
    // using the parallel-axis theorem; symmetry keeps the composite COM at 0.
    const torsoInertia = tensor((2 / 5) * sphereMass * 0.25 ** 2, 0, [0, 0, 0]);
    let torsoMass = sphereMass;
    for (const end of diagonals) {
        // Floor the translated links, not the fixed parts of the composite torso.
        const aux = capsule(end, 0);
        torsoMass += aux.mass;
        const shift = tensor(aux.mass * Math.hypot(...aux.center) ** 2, -aux.mass, aux.center);
        for (let i = 0; i < 3; i++)
            for (let j = 0; j < 3; j++) torsoInertia[i][j] += aux.inertia[i][j] + shift[i][j];
    }
    const bodies = [
        {
            position: length([0, 0.55, 0]),
            rotation: UP,
            center: [0, 0, 0] as V3,
            mass: torsoMass * units.mass,
            // The fourfold symmetry makes the body axes principal axes.
            inertia: principalInertia(
                identity,
                torsoInertia.map((row, i) => row[i]),
            ).map((row) => row.map((x) => x * units.inertia)),
            foot: undefined as V3 | undefined,
        },
    ];
    const joints = [];
    for (const [leg, end] of diagonals.entries()) {
        for (const ankle of [false, true]) {
            const a = ankle ? bodies.length - 1 : 0;
            const b = bodies.length;
            const positive = leg === 0 || leg === 3;
            const axis: V3 = ankle
                ? [(leg % 2 ? 1 : -1) * Math.SQRT1_2, Math.SQRT1_2, 0]
                : [0, 0, 1];
            const midpoint = ankle ? ((positive ? 1 : -1) * 50 * Math.PI) / 180 : 0;
            const limit = ((ankle ? 20 : 30) * Math.PI) / 180;
            const home = ankle ? (positive ? 1 : -1) : 0;
            const tip = ankle ? (end.map((x) => 2 * x) as V3) : end;
            const geom = capsule(tip);
            const inertia = geom.inertia.map((row) => row.map((x) => x * units.inertia));
            const parent = bodies[a];
            const anchorA = length(end);
            const offset = rotate(parent.rotation, anchorA);
            const rotation = qmul(parent.rotation, axisAngle(axis, home));
            bodies.push({
                position: parent.position.map((x, i) => x + offset[i]) as V3,
                rotation,
                center: length(geom.center),
                mass: geom.mass * units.mass,
                inertia,
                foot: ankle ? length(tip) : undefined,
            });
            const frameB = ankle ? axisAngle([-axis[1], axis[0], 0], Math.PI / 2) : identity;
            joints.push({
                a: a + 1,
                b: b + 1,
                axis,
                anchorA,
                frameB,
                // Box3D measures the angle about a frame centered on the MJCF interval.
                frameA: qmul(axisAngle(axis, midpoint), frameB),
                midpoint,
                lower: -limit,
                upper: limit,
            });
        }
    }
    // Carry each joint's armature on both bodies. Isotropic rotors avoid the
    // angular-momentum drift Box3D exhibits with the rank-one rotor on thin links.
    for (const { a, b } of joints)
        for (const body of [a, b])
            for (let i = 0; i < 3; i++) bodies[body - 1].inertia[i][i] += units.armature;

    // Match MJCF aligned-axis damping with a low-frequency Box3D spring,
    // using the final inertias after all rotors have been added.
    const hertz = 0.01 / units.time;
    const springs = joints.map((joint) => {
        const { a, b, axis } = joint;
        const mobility = (body: number) =>
            invert(bodies[body - 1].inertia).reduce(
                (sum, row, i) => sum + row.reduce((v, x, j) => v + x * axis[i] * axis[j], 0),
                0,
            );
        const dampingRatio = (units.damping * (mobility(a) + mobility(b))) / (4 * Math.PI * hertz);
        return { ...joint, hertz, dampingRatio };
    });
    // Actuator order is leg 4, then legs 1–3, hip before ankle in each pair.
    return {
        bodies,
        joints: springs,
        motors: [...springs.slice(6), ...springs.slice(0, 6)],
        units,
        radius: 0.08 * scale,
    };
}

export function antRows(scale = 1, groundHalfExtent = ANT_GROUND_HALF_EXTENT * scale): SceneRows {
    const model = antModel(scale);
    const bodyCount = model.bodies.length + 1;
    const jointCount = model.joints.length;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    bodies.set([0, -scale, 0, 0, ...identity]);
    bodies[61] = -scale;
    model.bodies.forEach((body, i) => {
        const o = (i + 1) * BODY_FLOATS;
        const offset = rotate(body.rotation, body.center);
        bodies.set(
            body.position.map((x, j) => x + offset[j]),
            o,
        );
        bodies.set(body.rotation, o + 4);
        bodies[o + 23] = 1;
        bodies[o + 24] = 1 / body.mass;
        writeLocalInertiaMatrix(bodies, o, body.inertia);
        const inverse = invert(body.inertia);
        for (let col = 0; col < 3; col++)
            for (let row = 0; row < 3; row++) bodies[o + 40 + 4 * col + row] = inverse[row][col];
        bodies.set(body.center, o + 52);
        bodies.set(body.position, o + 60);
    });
    const colors = colorJoints(
        model.joints.map(({ a, b }) => [a, b]),
        new Set(model.bodies.map((_, i) => i + 1)),
    );
    const joints = new Float32Array(jointCount * JOINT_FLOATS);
    const ids = new Uint32Array(joints.buffer);
    model.joints.forEach((j, i) => {
        const o = i * JOINT_FLOATS;
        ids.set([j.a, j.b, 1, colors[i]], o);
        joints.set(j.anchorA, o + 4);
        joints.set(j.frameA, o + 12);
        joints.set(j.frameB, o + 16);
        joints.set([j.hertz, j.dampingRatio, 0, 1, j.lower, j.upper], o + 56);
    });
    const shapes = new Float32Array(5 * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    shapeIds.set([0, SHAPE_KIND.box]);
    shapes.set([groundHalfExtent, scale, groundHalfExtent], 8);
    const contacts = new Uint32Array(4 * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    let i = 0;
    for (const [body, { foot }] of model.bodies.entries()) {
        if (!foot) continue;
        const s = (i + 1) * SHAPE_FLOATS;
        shapeIds.set([body + 1, SHAPE_KIND.sphere], s);
        shapes.set([...foot, model.radius, ...foot, Math.min(0.05, model.radius / 8)], s + 4);
        const c = i * CONTACT_FLOATS;
        contacts.set([0, body + 1, NO_ID, 0, 0, i + 1], c);
        materials[c + 8] = ANT_FRICTION;
        i++;
    }
    return {
        gravity: [0, -9.81, 0],
        subStepCount: ANT_SUB_STEP_COUNT,
        jointHertz: ANT_JOINT_HERTZ,
        contactSpeed: model.units.contactSpeed,
        bodyCount,
        jointCount,
        bodies,
        joints,
        contacts,
        shapes,
        colors: [...new Set([...colors, 22])].sort((a, b) => a - b),
        contactColors: [22],
        dynamicContacts: true,
    };
}
