import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, HULL_WORDS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import type { MenagerieGeometry } from "./menagerie-geometry";
import cooked from "./menagerie-hulls.json";
import { rotate } from "./scene";

const hullsByName: Readonly<Record<string, typeof cooked.box>> = cooked;
const margin = (r: number) => Math.min(0.05, 0.125 * r);
const magnitude = (a: readonly number[], b: readonly number[]) =>
    Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function menagerieContactRows(
    model: readonly { geometries: readonly MenagerieGeometry[] }[],
    jointed: readonly (readonly [number, number])[],
    prefix: string,
    meshScale: number,
    groundHalfExtents: readonly number[],
    floorFriction: number,
    selfFriction = floorFriction,
    selfContacts = true,
) {
    const geometries = model.flatMap(({ geometries }, i) =>
        geometries.map((g) => ({ g, body: i + 1 })),
    );
    const shapes = new Float32Array((geometries.length + 1) * SHAPE_FLOATS);
    const ids = new Uint32Array(shapes.buffer);
    ids.set([0, SHAPE_KIND.box]);
    shapes.set(groundHalfExtents, 8);
    const hulls = new Uint32Array(
        geometries.filter(({ g }) => g.kind === "hull" || g.kind === "box").length * HULL_WORDS,
    );
    const floats = new Float32Array(hulls.buffer);
    const bytes = new Uint8Array(hulls.buffer);
    let h = 0;
    for (const [i, { g, body }] of geometries.entries()) {
        const s = (i + 1) * SHAPE_FLOATS;
        if (g.kind === "capsule" || g.kind === "sphere") {
            const [a, b] = g.kind === "capsule" ? [g.a, g.b] : [g.center, g.center];
            ids.set([body, SHAPE_KIND[g.kind]], s);
            shapes.set([...a, g.radius, ...b, margin(g.radius + 0.5 * magnitude(a, b))], s + 4);
            continue;
        }
        const hull = g.kind === "box" ? cooked.box : hullsByName[`${prefix}/${g.name}`];
        if (!hull) throw new Error(`Missing cooked CUDA hull: ${prefix}/${g.name}`);
        const center = g.kind === "box" ? g.center : hull.center.map((x) => x * meshScale);
        const inner = g.kind === "box" ? Math.min(...g.halfExtents) : hull.innerRadius * meshScale;
        const points =
            g.kind === "box"
                ? hull.points.map((v) =>
                      rotate(
                          g.rotation,
                          v.map((x, k) => x * g.halfExtents[k]),
                      ).map((x, k) => x + center[k]),
                  )
                : hull.points.map((v) => v.map((x) => x * meshScale));
        const planes =
            g.kind === "box"
                ? hull.planes.map((v, i) => {
                      const n = rotate(g.rotation, v.slice(0, 3));
                      return [
                          ...n,
                          g.halfExtents[i >> 1] + n.reduce((sum, x, k) => sum + x * center[k], 0),
                      ];
                  })
                : hull.planes.map(([x, y, z, d]) => [x, y, z, d * meshScale]);
        const o = h * HULL_WORDS;
        floats.set([...center, inner], o);
        hulls.set([points.length, planes.length, hull.edges.length], o + 4);
        floats.set(points.flat(), o + 7);
        floats.set(planes.flat(), o + 199);
        bytes.set(hull.edges.flat(), 4 * (o + 455));
        bytes.set(hull.vertexEdges, 4 * (o + 647));
        bytes.set(hull.faceEdges, 4 * (o + 663));
        ids.set([body, SHAPE_KIND.hull, h++], s);
        // Box3D transforms the hull's local AABB, not each hull vertex.
        const lo = [0, 1, 2].map((k) => Math.min(...points.map((v) => v[k])));
        const hi = [0, 1, 2].map((k) => Math.max(...points.map((v) => v[k])));
        shapes.set(
            lo.map((x, k) => 0.5 * (x + hi[k])),
            s + 4,
        );
        shapes.set(
            lo.map((x, k) => 0.5 * (hi[k] - x)),
            s + 8,
        );
        shapes[s + 11] = margin(Math.max(...points.map((v) => magnitude(v, center))));
    }
    const excluded = new Set(jointed.map(([a, b]) => `${Math.min(a, b)}/${Math.max(a, b)}`));
    const pairs: [number, number][] = [];
    for (let i = 0; i <= geometries.length; i++) {
        const a = i * SHAPE_FLOATS;
        if (i && !selfContacts) break;
        for (let j = i + 1; j <= geometries.length; j++) {
            const b = j * SHAPE_FLOATS;
            if (ids[a] === ids[b] || excluded.has(`${ids[a]}/${ids[b]}`)) continue;
            // Box3D dispatches hull/round and capsule/sphere in that order; same kinds keep pair order.
            const flip =
                (ids[b + 1] === SHAPE_KIND.hull && ids[a + 1] < SHAPE_KIND.box) ||
                (ids[b + 1] === SHAPE_KIND.capsule && ids[a + 1] === SHAPE_KIND.sphere);
            pairs.push(flip ? [j, i] : [i, j]);
        }
    }
    const contacts = new Uint32Array(pairs.length * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    for (const [k, [i, j]] of pairs.entries()) {
        const a = ids[i * SHAPE_FLOATS],
            b = ids[j * SHAPE_FLOATS];
        const o = k * CONTACT_FLOATS;
        contacts.set([a, b, NO_ID, 0, i, j, 0, 0], o);
        materials[o + 8] = a && b ? selfFriction : floorFriction;
    }
    const contactColors = Array.from({ length: 23 }, (_, i) => i);
    return { shapes, hulls, contacts, contactColors, colors: contactColors, dynamicContacts: true };
}
