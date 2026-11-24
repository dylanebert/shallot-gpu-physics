import { qmul } from "./humanoid-rows";
import { rotate } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];

export type MenagerieGeometry = { name: string } & (
    | { kind: "hull"; points: V3[] }
    | { kind: "box"; center: V3; rotation: Q4; halfExtents: V3 }
    | { kind: "capsule"; a: V3; b: V3; radius: number }
    | { kind: "sphere"; center: V3; radius: number }
);

type SourceGeometry = {
    name: string;
    link: string;
    points?: number[][];
    a?: number[];
    b?: number[];
    center?: number[];
    halfExtents?: number[];
    quaternion?: number[];
    radius?: number;
};

/** Convert MJCF link-local geometry to the scaled body frame. */
export function menagerieGeometry(
    source: readonly SourceGeometry[],
    link: string,
    scale = 1,
    rotation: Q4 = [0, 0, 0, 1],
    anchor: readonly number[] = [0, 0, 0],
): MenagerieGeometry[] {
    const length = (v: number[]) => v.map((x) => x * scale) as V3;
    const point = (v: number[]) => rotate(rotation, length(v)).map((x, k) => x + anchor[k]) as V3;
    return source
        .filter((g) => g.link === link)
        .map((g) => {
            const { name } = g;
            if (g.points) return { name, kind: "hull", points: g.points.map(point) };
            if (g.halfExtents)
                return {
                    name,
                    kind: "box",
                    center: point(g.center!),
                    rotation: qmul(rotation, g.quaternion!),
                    halfExtents: length(g.halfExtents),
                };
            const radius = g.radius! * scale;
            if (g.a) return { name, kind: "capsule", a: point(g.a), b: point(g.b!), radius };
            return { name, kind: "sphere", center: point(g.center!), radius };
        });
}
